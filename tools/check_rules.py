"""Measure the training-image and label checks of the GUI on a dataset.

The rules mirror src/lib/consensus.ts (which methods to trust, the training
outlier vote, the label vote). Each scenario plants known mistakes and counts
how many the checks find and how many clean images they flag:

    clean  the dataset as it is
    swap   N ok_ test images labelled ng_ and N defects (one per kind) labelled ok_
    mix    N defects (one per kind) moved from the test set into the training set

    .venv/bin/python -m tools.check_rules samples/ネジ検査 --size 64 --preprocess align
    .venv/bin/python -m tools.check_rules samples/基板配線 --scenarios clean,swap --plant 2
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

TRUSTED_AUROC = 0.9
IMAGE_AUROC_GAP = 0.15
FALLBACK = 3
MIN_IMAGES_FOR_FENCE = 5
TYPICAL_NORMAL_QUANTILE = 0.9
SCENARIOS = ("clean", "swap", "mix")


@dataclass
class MethodResult:
    """What the checks need from one fitted method."""

    method: str
    calibration: List[float]  # held-out score of each training image
    test: List[float]  # score of each test image
    threshold: float  # auto threshold: a score at or above it is NG
    image_auroc: Optional[float] = None
    pixel_auroc: Optional[float] = None


@dataclass
class Scenario:
    name: str
    train_names: List[str]
    test_names: List[str]
    labels: Dict[str, str]  # label each test image is checked against ("OK" / "NG")
    wrong_labels: Set[str] = field(default_factory=set)
    mixed_in: Set[str] = field(default_factory=set)


def upper_fence(scores: Sequence[float]) -> Optional[float]:
    """Tukey's upper fence Q3 + 1.5 IQR (numpy-style quantiles); None below five scores."""
    if len(scores) < MIN_IMAGES_FOR_FENCE:
        return None
    q1, q3 = np.quantile(np.asarray(scores, dtype=float), [0.25, 0.75])
    return float(q3 + 1.5 * (q3 - q1))


def typical_normal(scores: Sequence[float]) -> float:
    """How high a typical normal part scores: the 90th percentile of the held-out training scores."""
    return float(np.quantile(np.asarray(scores, dtype=float), TYPICAL_NORMAL_QUANTILE)) if len(scores) else 0.0


def trusted_methods(results: Sequence[MethodResult]) -> List[str]:
    """The methods whose verdicts are combined, as trustedMethods in consensus.ts."""
    rated = [
        (r.method, r.pixel_auroc if r.pixel_auroc is not None else r.image_auroc)
        for r in results
        if (r.pixel_auroc if r.pixel_auroc is not None else r.image_auroc) is not None
    ]
    if not rated:
        return [r.method for r in results]
    good = [m for m, a in rated if a >= TRUSTED_AUROC]
    if len(good) >= 2:
        chosen = good
    else:
        chosen = [m for m, _ in sorted(rated, key=lambda x: (-x[1], x[0]))[:FALLBACK]]
    by = {r.method: r for r in results}
    masked = [m for m in chosen if by[m].pixel_auroc is not None and by[m].image_auroc is not None]
    if len(masked) < 2:
        return chosen
    best = max(by[m].image_auroc for m in masked)
    close = [m for m in chosen if m not in masked or by[m].image_auroc >= best - IMAGE_AUROC_GAP - 1e-9]
    if sum(m in masked for m in close) >= 2:
        return close
    top_two = sorted(masked, key=lambda m: (-by[m].image_auroc, m))[:2]
    return [m for m in chosen if m not in masked or m in top_two]


def training_flags(results: Sequence[MethodResult], names: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    """Per training image: (methods finding it above their fence, methods voting)."""
    votes = {n: [0, 0] for n in names}
    for r in results:
        fence = upper_fence(r.calibration)
        if fence is None:
            continue
        for n, s in zip(names, r.calibration):
            votes[n][1] += 1
            votes[n][0] += s > fence
    return {n: (v[0], v[1]) for n, v in votes.items()}


def training_suspicious(results: Sequence[MethodResult], names: Sequence[str]) -> Set[str]:
    """Training images at least half of the methods find to be outliers."""
    return {n for n, (f, v) in training_flags(results, names).items() if f > 0 and f * 2 >= v}


def label_against(results: Sequence[MethodResult], names: Sequence[str], labels: Dict[str, str]) -> Dict[str, int]:
    """Per labelled test image, how many methods contradict its label.

    An ok_ image is contradicted when a method judges it NG; an ng_ image when a
    method scores it like a typical normal part (a faint, merely missed defect is not).
    """
    out = {}
    for i, n in enumerate(names):
        if labels.get(n) not in ("OK", "NG"):
            continue
        against = 0
        for r in results:
            s = r.test[i]
            against += s >= r.threshold if labels[n] == "OK" else s <= typical_normal(r.calibration)
        out[n] = against
    return out


def label_suspicious(results: Sequence[MethodResult], names: Sequence[str], labels: Dict[str, str]) -> Set[str]:
    """Labelled test images more than half of at least two methods contradict."""
    voters = len(results)
    if voters < 2:
        return set()
    return {n for n, a in label_against(results, names, labels).items() if a * 2 > voters}


def defect_kind(name: str) -> str:
    """ng_burr_003.png -> ng_burr; the kind a defect image belongs to."""
    return name.rsplit("_", 1)[0]


def one_per_kind(names: Sequence[str], n: int) -> List[str]:
    """Up to n defect images, the first of each kind in name order."""
    kinds: Dict[str, str] = {}
    for name in sorted(names):
        if name.startswith("ng_"):
            kinds.setdefault(defect_kind(name), name)
    return sorted(kinds.values())[:n]


def make_scenario(name: str, train_names: Sequence[str], test_names: Sequence[str], plant: int) -> Scenario:
    """The clean / swap / mix setup; labels come from the file names."""
    labels = {n: "NG" if n.startswith("ng_") else "OK" for n in test_names if n.startswith(("ok_", "ng_"))}
    if name == "clean":
        return Scenario(name, list(train_names), list(test_names), labels)
    if name == "swap":
        oks = [n for n in sorted(test_names) if labels.get(n) == "OK"][:plant]
        ngs = one_per_kind(test_names, plant)
        for n in oks:
            labels[n] = "NG"
        for n in ngs:
            labels[n] = "OK"
        return Scenario(name, list(train_names), list(test_names), labels, wrong_labels=set(oks + ngs))
    if name == "mix":
        moved = one_per_kind(test_names, plant)
        mixed = ["ok_mix_" + n for n in moved]
        rest = [n for n in test_names if n not in moved]
        return Scenario(name, list(train_names) + mixed, rest, {n: labels[n] for n in rest if n in labels}, mixed_in=set(mixed))
    raise ValueError(f"unknown scenario: {name}")


@dataclass
class Report:
    scenario: str
    trusted: List[str]
    training_flagged: Set[str]
    label_flagged: Set[str]
    planted_training: Set[str]
    planted_labels: Set[str]
    seconds: float = 0.0

    def line(self) -> str:
        found_t = len(self.training_flagged & self.planted_training)
        found_l = len(self.label_flagged & self.planted_labels)
        t = f"学習画像の点検 {len(self.training_flagged)} 枚"
        if self.planted_training:
            t += f" (混入 {found_t}/{len(self.planted_training)})"
        lab = f"ラベルの点検 {len(self.label_flagged)} 枚"
        if self.planted_labels:
            lab += f" (入れ替え {found_l}/{len(self.planted_labels)})"
        return f"{self.scenario:6s} | 手法 {len(self.trusted)} ({', '.join(self.trusted)}) | {t} | {lab} | {self.seconds:.0f} 秒"


def evaluate(scenario: Scenario, results: Sequence[MethodResult]) -> Report:
    trusted = set(trusted_methods(results))
    chosen = [r for r in results if r.method in trusted]
    return Report(
        scenario.name,
        [r.method for r in chosen],
        training_suspicious(chosen, scenario.train_names),
        label_suspicious(chosen, scenario.test_names, scenario.labels),
        scenario.mixed_in,
        scenario.wrong_labels,
    )


FitFn = Callable[[Scenario], List[MethodResult]]


def fit_dataset(path: str, size: int, preprocess: str, min_area: int, fpr: float) -> Tuple[List[str], List[str], FitFn]:
    """Loads the dataset as the GUI does and returns a function fitting every method for a scenario."""
    from methods import gui_server as gs
    from methods.base import compute_auto_threshold, region_score
    from methods.compare import auroc, pixel_auroc
    from methods.registry import discover_methods

    data = gs._load(gs.EngineState(), gs._dataset_dir(path), size, preprocess)
    images = dict(zip(data.train_names, data.train))
    tests = dict(data.test)
    images.update({"ok_mix_" + n: img for n, img in tests.items()})
    methods = discover_methods()

    def fit(scenario: Scenario) -> List[MethodResult]:
        train = np.stack([images[n] for n in scenario.train_names])
        x = np.stack([tests[n] for n in scenario.test_names])
        # Image AUROC against the labels being checked, wrong ones included, as in the GUI.
        labelled = [i for i, n in enumerate(scenario.test_names) if n in scenario.labels]
        truth = [int(scenario.labels[scenario.test_names[i]] == "NG") for i in labelled]
        out = []
        for mid, cls in methods.items():
            det = cls().fit_calibrate(train, min_area=min_area, allowed_fpr=fpr)
            maps = det.anomaly_maps(x)
            out.append(
                MethodResult(
                    mid,
                    [region_score(m, min_area) for m in det.calibration_maps_],
                    [region_score(m, min_area) for m in maps],
                    compute_auto_threshold(det.calibration_maps_, min_area, fpr),
                    image_auroc=auroc(truth, [float(maps[i].max()) for i in labelled]),
                    pixel_auroc=pixel_auroc(list(zip(scenario.test_names, maps)), data.masks),
                )
            )
        return out

    return list(data.train_names), [n for n, _ in data.test], fit


def run(train_names: Sequence[str], test_names: Sequence[str], fit: FitFn, scenarios: Sequence[str], plant: int) -> List[Report]:
    reports = []
    for name in scenarios:
        scenario = make_scenario(name, train_names, test_names, plant)
        t0 = time.perf_counter()
        report = evaluate(scenario, fit(scenario))
        report.seconds = time.perf_counter() - t0
        reports.append(report)
    return reports


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset", help="dataset folder with train/ and test/")
    p.add_argument("--size", type=int, default=64, help="analysis size (long side)")
    p.add_argument("--preprocess", default="none", choices=["none", "align"])
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--fpr", type=float, default=0.02, help="allowed false-positive rate")
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--plant", type=int, default=5, help="labels swapped each way / defects mixed in")
    args = p.parse_args(argv)
    scenarios = [s for s in args.scenarios.split(",") if s]
    unknown = [s for s in scenarios if s not in SCENARIOS]
    if unknown:
        p.error(f"unknown scenario: {', '.join(unknown)}")
    train_names, test_names, fit = fit_dataset(args.dataset, args.size, args.preprocess, args.min_area, args.fpr)
    print(f"# {args.dataset}  学習 {len(train_names)} 枚 / 評価 {len(test_names)} 枚  {args.size} px  前処理 {args.preprocess}")
    for report in run(train_names, test_names, fit, scenarios, args.plant):
        print(report.line(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
