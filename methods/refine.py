"""Narrow the defect regions of a CNN method with a pixel-level method.

A CNN feature sees a wide neighbourhood, so a defect of a few pixels shows up as
a hill several times its size. The judgement stays the CNN's; each region it
reports keeps only the pixels a pixel-level method also flags (its "focus":
map >= its own auto threshold), or stays whole when that method flags too few of
them (``base.FOCUS_SHARE``). Which method narrows best, or none, depends on the
parts (it helps on printed boards, hurts on screws): it is chosen per dataset
without defect images, by the IoU on synthetic defects pasted into held-out
training images.
Measured in TASKS.md.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from methods.base import _label_regions, defect_mask, narrow_labels
from methods.preprocess import foreground_mask

#: Pixel-level methods tried for narrowing.
CANDIDATES = ("pca_patch", "padim_lite", "pixel_zscore")
#: Fewer training images than this: no choice (too few to hold some out).
MIN_IMAGES = 5
#: Share of the training images that get synthetic defects (fitted without them).
VAL_SHARE = 0.2
#: At least this many synthetic defects.
SYNTHETIC = 12
#: A method must beat keeping the regions whole by this much mean IoU.
MARGIN = 0.02
#: Positions tried to place a synthetic defect on the part.
PLACEMENT_TRIES = 20
#: Range of the colour shift of a synthetic defect (per channel, either sign).
SHIFT = (0.08, 0.2)

#: What narrowing does, for the ``algorithm`` text of the methods that use it.
ALGORITHM_NOTE_JA = (
    "学習時に、学習画像の 2 割に疑似欠陥 (画像の別の場所の小片を色をずらして貼ったもの。部品のある画像では部品の上) を作り、"
    "残りで学習したモデルで、画素単位の手法 (PCA パッチ再構成・PaDiM-Lite・画素 Z スコア) で検出領域を絞ったときの IoU を比べます。"
    "いちばん良い手法 (どれも絞らないより良くなければ絞らない) を選び、判定はそのまま、検出した各領域をその手法も異常とした画素だけに絞って"
    "表示します (その画素がない領域はそのまま)。"
)
ALGORITHM_NOTE_EN = (
    "When fitting, synthetic defects (a small piece of the image pasted elsewhere with its colour shifted, on the "
    "part when there is one) are put into a fifth of the training images, and models fitted on the rest compare the "
    "IoU of the detected regions narrowed by a pixel-level method (PCA patch reconstruction, PaDiM-Lite, pixel "
    "z-score). The best one is chosen (none unless it beats the regions as they are); the verdict stays, and each "
    "detected region is shown narrowed to the pixels that method also flags (kept whole when it flags none)."
)


def refine_regions(mask: np.ndarray, focus: Optional[np.ndarray], min_area: int) -> np.ndarray:
    """Each connected region of ``mask`` narrowed to its ``focus`` pixels; whole if it has too few of them.

    ``mask`` holds the regions of at least ``min_area`` pixels (``defect_mask``).
    """
    mask = np.asarray(mask, dtype=bool)
    if focus is None:
        return mask.copy()
    labels, count, _ = _label_regions(mask)
    return narrow_labels(labels, count, focus, min_area) > 0


def _box(rng: np.random.Generator) -> Tuple[int, int]:
    """(height, width): a 5..8 px square or a 2 px wide line of 12..20 px."""
    if rng.random() < 0.5:
        side = int(rng.integers(5, 9))
        return side, side
    length = int(rng.integers(12, 21))
    return (2, length) if rng.random() < 0.5 else (length, 2)


def synthetic_defect(image: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """``(image, mask)``: a small piece of the image copied elsewhere with its colour shifted.

    On images with a part on a table it lands on the part (defects on the table
    are too easy for pixel-level methods and pick the wrong one).
    """
    h, w, _ = image.shape
    hh, ww = _box(rng)
    hh, ww = min(hh, h), min(ww, w)
    fg = foreground_mask(image)
    on_part = 0.05 < fg.mean() < 0.95
    ys, xs = np.nonzero(fg) if on_part else np.nonzero(np.ones((h, w), dtype=bool))

    def corner(i: int) -> Tuple[int, int]:
        return int(np.clip(ys[i] - hh // 2, 0, h - hh)), int(np.clip(xs[i] - ww // 2, 0, w - ww))

    tries = [corner(int(i)) for i in rng.integers(len(ys), size=PLACEMENT_TRIES if on_part else 1)]
    y, x = max(tries, key=lambda c: fg[c[0]:c[0] + hh, c[1]:c[1] + ww].sum())
    sy, sx = corner(int(rng.integers(len(ys))))
    shift = rng.choice([-1.0, 1.0]) * rng.uniform(*SHIFT, 3)
    out = image.copy()
    out[y:y + hh, x:x + ww] = np.clip(image[sy:sy + hh, sx:sx + ww] + shift, 0.0, 1.0)
    mask = np.zeros((h, w), dtype=bool)
    mask[y:y + hh, x:x + ww] = True
    return out, mask


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / union) if union else 0.0


def choose_refiner(
    fit_detector: Callable[[np.ndarray], Any],
    images: np.ndarray,
    min_area: int,
    allowed_fpr: float,
    seed: int,
    candidates: Sequence[str] = CANDIDATES,
) -> Tuple[Optional[str], Dict[str, float]]:
    """The candidate that narrows best on synthetic defects (None: keep the regions), and every mean IoU.

    ``fit_detector`` fits and calibrates the method to narrow on the images it
    is given. ``"none"`` in the scores is the IoU of its regions as they are.
    """
    from methods.registry import discover_methods

    images = np.asarray(images)
    n = len(images)
    if n < MIN_IMAGES:
        return None, {}
    n_val = max(1, int(round(n * VAL_SHARE)))
    fit_part, held = images[:-n_val], images[-n_val:]
    rng = np.random.default_rng(seed)
    pasted = [synthetic_defect(im, rng) for im in held for _ in range(math.ceil(SYNTHETIC / n_val))]
    x = np.stack([im for im, _ in pasted])
    truth = [m for _, m in pasted]

    det = fit_detector(fit_part)
    regions = [defect_mask(m >= det.auto_threshold_, min_area) for m in det.anomaly_maps(x)]
    scores = {"none": float(np.mean([_iou(r, t) for r, t in zip(regions, truth)]))}
    registry = discover_methods()
    for mid in candidates:
        ref = registry[mid]().fit_calibrate(fit_part, min_area=min_area, allowed_fpr=allowed_fpr)
        focus = [m >= ref.auto_threshold_ for m in ref.anomaly_maps(x)]
        scores[mid] = float(np.mean([_iou(refine_regions(r, f, min_area), t) for r, f, t in zip(regions, focus, truth)]))
    best = max(candidates, key=lambda k: scores[k])
    choice = best if scores[best] > scores["none"] + MARGIN else None
    return choice, {k: round(v, 4) for k, v in scores.items()}


class RefinedLocalization:
    """Mixin for a detector (before ``VisualAnomalyDetectorBase`` in the bases) whose
    regions are narrowed when ``params["refine"]`` is on.

    After ``fit_calibrate``: ``refine_`` is ``{"method": id or None, "scores": {...}}``
    (None when off or with too few images) and ``focus_masks`` gives the chosen
    method's focus per image. The detector's own maps and threshold do not change.
    """

    refine_: Optional[Dict[str, Any]] = None
    refiner_: Any = None

    def fit_calibrate(
        self,
        normal_images: np.ndarray,
        strategy: str = "loo",
        min_area: int = 20,
        max_folds: int = 10,
        allowed_fpr: float = 0.0,
    ):
        options = dict(strategy=strategy, min_area=min_area, max_folds=max_folds, allowed_fpr=allowed_fpr)
        super().fit_calibrate(normal_images, **options)  # type: ignore[misc]
        self.refine_, self.refiner_ = None, None
        params: Dict[str, Any] = self.params  # type: ignore[attr-defined]
        if not params.get("refine", False):
            return self

        def fit_plain(images: np.ndarray):
            return type(self)({**params, "refine": False}).fit_calibrate(images, **options)

        choice, scores = choose_refiner(fit_plain, normal_images, min_area, allowed_fpr, int(params.get("seed", 0)))
        if scores:
            self.refine_ = {"method": choice, "scores": scores}
        if choice is not None:
            from methods.registry import discover_methods

            self.refiner_ = discover_methods()[choice]().fit_calibrate(normal_images, **options)
        return self

    def focus_masks(self, images: np.ndarray) -> List[Optional[np.ndarray]]:
        if self.refiner_ is None:
            return [None] * len(images)
        threshold = self.refiner_.auto_threshold_
        return [m >= threshold for m in self.refiner_.anomaly_maps(np.asarray(images))]
