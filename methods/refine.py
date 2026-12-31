"""Narrow the defect regions of a CNN method with a pixel-level method.

A CNN feature sees a wide neighbourhood, so a defect of a few pixels shows up as
a hill several times its size. The judgement stays the CNN's; each region it
reports keeps only the pixels a pixel-level method also flags (its "focus":
map >= its own auto threshold, less the reactions of ``trusted_focus``), or
stays whole when too few of them are left (``base.FOCUS_SHARE``). Which method narrows best, or none, depends on the
parts (it helps on printed boards, hurts on screws): it is chosen per dataset
without defect images, by the IoU on synthetic defects pasted into held-out
training images.
Measured in TASKS.md.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy import ndimage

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
#: A method must beat keeping the regions whole by this much mean IoU. Where narrowing
#: hurts the real defects (screws) the gain stayed under 0.04, elsewhere it was over 0.25.
MARGIN = 0.1
#: Reactions of a pixel-level method within this many pixels are compared (``trusted_focus``).
FOCUS_RADIUS = 12
#: A reaction weaker than this share of the strongest one nearby is texture, not the defect.
MIN_STRENGTH = 0.5
#: The defect is where the CNN map comes this close to its highest value nearby.
PEAK_SHARE = 0.98
#: Positions tried to place a synthetic defect on the part.
PLACEMENT_TRIES = 20
#: Range of the colour shift of a synthetic defect (per channel, either sign).
SHIFT = (0.08, 0.2)

#: What narrowing does, for the ``algorithm`` text of the methods that use it.
ALGORITHM_NOTE_JA = (
    "学習時に、学習画像の 2 割に疑似欠陥 (画像の別の場所の小片を色をずらして貼ったもの。部品のある画像では部品の上) を作り、"
    "残りで学習したモデルで、画素単位の手法 (PCA パッチ再構成・PaDiM-Lite・画素 Z スコア) で検出領域を絞ったときの IoU を比べます。"
    "いちばん良い手法 (どれも絞らないよりはっきり良くなければ絞らない) を選び、判定はそのまま、検出した各領域をその手法も異常とした画素だけに絞って"
    "表示します。近くの強い反応に比べて弱い反応と、異常度の山の頂上から離れた反応は、模様とみなして使いません (使える画素が少ない領域はそのまま)。"
)
ALGORITHM_NOTE_EN = (
    "When fitting, synthetic defects (a small piece of the image pasted elsewhere with its colour shifted, on the "
    "part when there is one) are put into a fifth of the training images, and models fitted on the rest compare the "
    "IoU of the detected regions narrowed by a pixel-level method (PCA patch reconstruction, PaDiM-Lite, pixel "
    "z-score). The best one is chosen (none unless it clearly beats the regions as they are); the verdict stays, and "
    "each detected region is shown narrowed to the pixels that method also flags. Reactions much weaker than one "
    "nearby, or away from the top of the anomaly hill, are taken for texture and left out (a region with too few "
    "pixels left stays whole)."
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


def trusted_focus(flagged: np.ndarray, strength: np.ndarray, amap: np.ndarray) -> np.ndarray:
    """``flagged`` without the connected parts that are probably not the defect.

    ``strength`` is the map of the pixel-level method that flagged the pixels,
    ``amap`` the map of the detector to narrow. A part goes when the method
    reacts far more strongly nearby (``MIN_STRENGTH``), or when it lies on the
    slope of the detector's hill and not at its top (``PEAK_SHARE``).
    """
    labels, count, _ = _label_regions(flagged)
    if count == 0:
        return np.zeros(labels.shape, dtype=bool)
    size = 2 * FOCUS_RADIUS + 1

    def best_share(values: np.ndarray, nearby: np.ndarray) -> np.ndarray:
        highest = np.maximum(ndimage.maximum_filter(nearby, size=size), 1e-9)
        return ndimage.maximum(values / highest, labels, np.arange(1, count + 1))

    strong = best_share(strength, np.where(flagged, strength, 0.0)) >= MIN_STRENGTH
    at_top = best_share(amap, amap) >= PEAK_SHARE
    return np.concatenate([[False], strong & at_top])[labels]


def _focus(refiner: Any, images: np.ndarray, maps: Sequence[np.ndarray], threshold: float) -> List[np.ndarray]:
    """What ``refiner`` flags on each image at ``threshold``, as far as it can be trusted; ``maps`` are the detector's."""
    return [trusted_focus(m >= threshold, m, a) for m, a in zip(refiner.anomaly_maps(images), maps)]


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


def can_choose(n_images: int) -> bool:
    """Whether there are enough training images to hold some out for the choice."""
    return n_images >= MIN_IMAGES


def choose_refiner(
    fit_first: Callable[[int], Any],
    threshold: float,
    refiners: Dict[str, Any],
    images: np.ndarray,
    min_area: int,
    seed: int,
) -> Tuple[Optional[str], Dict[str, float]]:
    """The refiner that narrows best on synthetic defects (None: keep the regions), and every mean IoU.

    ``fit_first(k)`` is the detector to narrow fitted on the first ``k`` images;
    ``threshold`` is the auto threshold it has when fitted on all of them, and
    ``refiners`` are the candidates fitted and calibrated on all of them. The
    models compared here have not seen the images with the synthetic defects,
    but use those thresholds: the ones in use later (with ten images, a
    threshold from eight can be several times higher). ``"none"`` in the scores
    is the IoU of the detector's regions as they are.
    """
    images = np.asarray(images)
    n = len(images)
    n_val = max(1, int(round(n * VAL_SHARE)))
    fit_part, held = images[:-n_val], images[-n_val:]
    rng = np.random.default_rng(seed)
    pasted = [synthetic_defect(im, rng) for im in held for _ in range(math.ceil(SYNTHETIC / n_val))]
    x = np.stack([im for im, _ in pasted])
    truth = [m for _, m in pasted]

    maps = fit_first(n - n_val).anomaly_maps(x)
    regions = [defect_mask(m >= threshold, min_area) for m in maps]

    def mean_iou(found: Sequence[np.ndarray]) -> float:
        return float(np.mean([_iou(f, t) for f, t in zip(found, truth)]))

    scores = {"none": mean_iou(regions)}
    for mid, refiner in refiners.items():
        focus = _focus(type(refiner)(refiner.params).fit(fit_part), x, maps, refiner.auto_threshold_)
        scores[mid] = mean_iou([refine_regions(r, f, min_area) for r, f in zip(regions, focus)])
    best = max(refiners, key=lambda k: scores[k])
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
    #: ``(training images, ...)`` a detector keeps from its calibration for ``fit`` and ``_fit_first``.
    _shared: Any = None

    def _shared_for(self, images: np.ndarray) -> Any:
        """What was kept for exactly these training images; None if nothing."""
        return self._shared if self._shared is not None and self._shared[0] is images else None

    def _fit_first(self, images: np.ndarray, k: int) -> Any:
        """A detector fitted on ``images[:k]``; ones with expensive features take them from ``_shared``."""
        return type(self)(self.params).fit(images[:k])  # type: ignore[attr-defined, call-arg]

    def fit_calibrate(
        self,
        normal_images: np.ndarray,
        strategy: str = "loo",
        min_area: int = 20,
        max_folds: int = 10,
        allowed_fpr: float = 0.0,
    ):
        options = dict(strategy=strategy, min_area=min_area, max_folds=max_folds, allowed_fpr=allowed_fpr)
        self.refine_, self.refiner_ = None, None
        try:
            super().fit_calibrate(normal_images, **options)  # type: ignore[misc]
            if self.params.get("refine", False) and can_choose(len(normal_images)):  # type: ignore[attr-defined]
                self._choose(normal_images, options)
        finally:
            self._shared = None  # the features of every training image: not needed any more
        return self

    def _choose(self, normal_images: np.ndarray, options: Dict[str, Any]) -> None:
        from methods.registry import discover_methods

        registry = discover_methods()
        refiners = {mid: registry[mid]().fit_calibrate(normal_images, **options) for mid in CANDIDATES}
        choice, scores = choose_refiner(
            lambda k: self._fit_first(normal_images, k),
            self.auto_threshold_,  # type: ignore[attr-defined]
            refiners,
            normal_images,
            options["min_area"],
            int(self.params.get("seed", 0)),  # type: ignore[attr-defined]
        )
        self.refine_ = {"method": choice, "scores": scores}
        self.refiner_ = refiners.get(choice)

    def focus_masks(self, images: np.ndarray, maps: Sequence[np.ndarray]) -> List[Optional[np.ndarray]]:
        if self.refiner_ is None:
            return [None] * len(images)
        return list(_focus(self.refiner_, np.asarray(images), maps, self.refiner_.auto_threshold_))
