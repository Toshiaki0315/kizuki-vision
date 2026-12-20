"""Compare rules for the auto threshold on labelled test images.

Each rule sets a threshold from the training images alone (except ``oracle``);
a test image is NG when a region of at least the min area survives it
(``region_score >= threshold``, the rule of ``detect``):

    region     region scores of held-out normal maps: the current rule (compute_auto_threshold)
    pixel_max  highest pixel of the held-out normal maps (ignores the min area)
    in_sample  region scores of the training images under the model fitted on them
    oracle     the best threshold for these test images (an upper bound: it sees the answers)

Reports, per method and rule, the recall, the false-positive rate and their
balanced accuracy, then their means over the methods and the worst
false-positive rate. On a dataset folder, or on larger sets generated with
another seed than samples/ (``--generate``):

    .venv/bin/python -m tools.check_thresholds samples/基板配線
    .venv/bin/python -m tools.check_thresholds --generate 基板配線,金属キズ,織物 --seed 7 \\
        --n-train 40 --n-test-ok 40 --n-per-defect 10
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RULES = ("region", "pixel_max", "in_sample", "oracle")

TestImages = List[Tuple[str, np.ndarray]]


@dataclass
class Outcome:
    """How one rule's threshold judges the labelled test images for one method."""

    method: str
    rule: str
    threshold: float
    recall: Optional[float]  # None without defect images
    fpr: Optional[float]  # None without normal images

    @property
    def balanced(self) -> Optional[float]:
        return balanced(self.recall, self.fpr)


def rates(scores: Sequence[float], labels: Sequence[bool], threshold: float) -> Tuple[Optional[float], Optional[float]]:
    """(recall, false-positive rate) when a score at or above ``threshold`` is NG; ``labels`` True = defect."""
    ng = [s >= threshold for s in scores]
    defects = [n for n, d in zip(ng, labels) if d]
    normals = [n for n, d in zip(ng, labels) if not d]
    recall = sum(defects) / len(defects) if defects else None
    fpr = sum(normals) / len(normals) if normals else None
    return recall, fpr


def balanced(recall: Optional[float], fpr: Optional[float]) -> Optional[float]:
    """Mean of the recall and the specificity; None unless there are both kinds of images."""
    return None if recall is None or fpr is None else (recall + 1.0 - fpr) / 2.0


def pixel_max_threshold(maps: Sequence[np.ndarray], allowed_fpr: float) -> float:
    """``compute_auto_threshold`` with each map's highest pixel instead of its region score."""
    if len(maps) == 0:
        return 0.5
    tops = sorted((float(np.nanmax(m)) for m in maps), reverse=True)
    allowed_ng = int(np.floor(allowed_fpr * len(tops) + 1e-9))
    return round(float(np.clip(tops[allowed_ng] + 1e-6, 0.05, 0.99)), 6)


def oracle_threshold(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """The threshold with the best balanced accuracy on these images (ties: the higher one)."""
    candidates = sorted(set(float(s) for s in scores)) + [max(scores) + 1e-6]
    best, best_value = candidates[-1], -1.0
    for thr in candidates:
        recall, fpr = rates(scores, labels, thr)
        value = balanced(recall, fpr)
        if value is None:  # one kind only: what there is of it
            value = recall if recall is not None else 1.0 - fpr  # type: ignore[operator]
        if value >= best_value:
            best, best_value = thr, value
    return best


def summarize(outcomes: Sequence[Outcome]) -> Dict[str, Dict[str, float]]:
    """Per rule: mean balanced accuracy, recall and false-positive rate, and the worst false-positive rate."""
    out: Dict[str, Dict[str, float]] = {}
    for rule in dict.fromkeys(o.rule for o in outcomes):
        rows = [o for o in outcomes if o.rule == rule]
        bal = [o.balanced for o in rows if o.balanced is not None]
        rec = [o.recall for o in rows if o.recall is not None]
        fpr = [o.fpr for o in rows if o.fpr is not None]
        out[rule] = {
            "balanced": float(np.mean(bal)) if bal else float("nan"),
            "recall": float(np.mean(rec)) if rec else float("nan"),
            "fpr": float(np.mean(fpr)) if fpr else float("nan"),
            "worst_fpr": float(max(fpr)) if fpr else float("nan"),
        }
    return out


def evaluate_method(
    method_id: str,
    train: np.ndarray,
    tests: TestImages,
    min_area: int = 20,
    allowed_fpr: float = 0.02,
    rules: Sequence[str] = RULES,
) -> List[Outcome]:
    """Fit ``method_id`` once (with held-out calibration) and judge the labelled test images under each rule."""
    from methods.base import compute_auto_threshold, region_score
    from methods.compare import expected_label
    from methods.registry import discover_methods

    det = discover_methods()[method_id]().fit_calibrate(train, min_area=min_area, allowed_fpr=allowed_fpr)
    labelled = [(name, img) for name, img in tests if expected_label(name) is not None]
    labels = [expected_label(name) == "NG" for name, _ in labelled]
    scores = [region_score(m, min_area) for m in det.anomaly_maps(np.stack([img for _, img in labelled]))]
    thresholds = {
        "region": lambda: det.auto_threshold_,
        "pixel_max": lambda: pixel_max_threshold(det.calibration_maps_, allowed_fpr),
        # The final model was fitted on every training image: its maps of them are in-sample.
        "in_sample": lambda: compute_auto_threshold(det.anomaly_maps(train), min_area, allowed_fpr),
        "oracle": lambda: oracle_threshold(scores, labels),
    }
    out = []
    for rule in rules:
        thr = float(thresholds[rule]())
        out.append(Outcome(method_id, rule, thr, *rates(scores, labels, thr)))
    return out


def generated_sets(
    names: Sequence[str], seed: int, n_train: int, n_test_ok: int, n_per_defect: int,
) -> List[Tuple[str, np.ndarray, TestImages]]:
    """Datasets rendered like samples/ (tools/make_samples.py) with ``seed``, as (label, train, tests)."""
    from tools.make_samples import DATASETS, FOLDER_NAMES, generate_dataset

    by_folder = {folder: ds for ds, folder in FOLDER_NAMES.items()}
    out = []
    for name in names:
        ds = by_folder.get(name, name)
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset: {name} (choose from {list(by_folder)})")
        data = generate_dataset(ds, seed, n_train, n_test_ok, n_per_defect)
        as_float = lambda img: img.astype(float) / 255.0  # noqa: E731 (as load_image)
        train = np.stack([as_float(img) for _, img in data["train"]])
        tests = [(n, as_float(img)) for n, img in data["test"]]
        out.append((f"{FOLDER_NAMES.get(ds, ds)} (seed {seed})", train, tests))
    return out


def folder_set(path: str, size: int, preprocess: str) -> Tuple[str, np.ndarray, TestImages]:
    """A dataset folder loaded as the GUI does (size, preprocessing)."""
    from methods import gui_server as gs

    data = gs._load(gs.EngineState(), gs._dataset_dir(path), size, preprocess)
    return path, np.stack(list(data.train)), list(data.test)


def _pct(v: Optional[float]) -> str:
    return "  —  " if v is None or np.isnan(v) else f"{v * 100:5.1f}%"


def report(label: str, train: np.ndarray, tests: TestImages, methods: Sequence[str], rules: Sequence[str],
           min_area: int, allowed_fpr: float) -> List[Outcome]:
    """Print one dataset's table and summary; returns its outcomes."""
    from methods.compare import expected_label

    n_ng = sum(expected_label(n) == "NG" for n, _ in tests)
    n_ok = sum(expected_label(n) == "OK" for n, _ in tests)
    print(f"# {label}  学習 {len(train)} 枚 / 評価 正常 {n_ok} 枚・欠陥 {n_ng} 枚  許容誤検出率 {allowed_fpr:.0%}")
    print(f"{'手法':<24}{'規則':<11}{'閾値':>7}  {'バランス正解率':>8}  {'検出率':>6}  {'誤検出率':>6}")
    outcomes: List[Outcome] = []
    for method in methods:
        for o in evaluate_method(method, train, tests, min_area, allowed_fpr, rules):
            outcomes.append(o)
            print(f"{o.method:<24}{o.rule:<11}{o.threshold:7.3f}  {_pct(o.balanced):>8}  {_pct(o.recall):>6}  {_pct(o.fpr):>6}",
                  flush=True)
    print_summary(outcomes)
    return outcomes


def print_summary(outcomes: Sequence[Outcome]) -> None:
    for rule, s in summarize(outcomes).items():
        print(f"平均 {rule:<10} バランス正解率 {_pct(s['balanced'])}  検出率 {_pct(s['recall'])}  "
              f"誤検出率 {_pct(s['fpr'])}  最悪の誤検出率 {_pct(s['worst_fpr'])}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    from methods.registry import discover_methods

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset", nargs="?", help="dataset folder with train/ and test/")
    p.add_argument("--generate", help="comma-separated datasets of tools/make_samples.py to render instead")
    p.add_argument("--seed", type=int, default=7, help="seed of the generated sets (samples/ uses 0)")
    p.add_argument("--n-train", type=int, default=40)
    p.add_argument("--n-test-ok", type=int, default=40)
    p.add_argument("--n-per-defect", type=int, default=10)
    p.add_argument("--size", type=int, default=64, help="analysis size of a dataset folder (long side)")
    p.add_argument("--preprocess", default="none", choices=["none", "align"])
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--fpr", type=float, default=0.02, help="allowed false-positive rate")
    p.add_argument("--methods", help="comma-separated method ids (default: all)")
    p.add_argument("--rules", default=",".join(RULES))
    args = p.parse_args(argv)

    if not args.dataset and not args.generate:
        p.error("give a dataset folder or --generate")
    rules = [r for r in args.rules.split(",") if r]
    if unknown := [r for r in rules if r not in RULES]:
        p.error(f"unknown rule: {', '.join(unknown)} (choose from {', '.join(RULES)})")
    registry = discover_methods()
    methods = [m for m in args.methods.split(",") if m] if args.methods else list(registry)
    if unknown := [m for m in methods if m not in registry]:
        p.error(f"unknown method: {', '.join(unknown)}")

    if args.generate:
        sets = generated_sets(args.generate.split(","), args.seed, args.n_train, args.n_test_ok, args.n_per_defect)
    else:
        sets = [folder_set(args.dataset, args.size, args.preprocess)]
    everything: List[Outcome] = []
    for label, train, tests in sets:
        everything += report(label, train, tests, methods, rules, args.min_area, args.fpr)
        print()
    if len(sets) > 1:
        print(f"# 全 {len(sets)} データセット")
        print_summary(everything)
    return 0


if __name__ == "__main__":
    sys.exit(main())
