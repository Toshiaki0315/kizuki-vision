"""Base interface for Kizuki-Vision unsupervised visual anomaly detectors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple
import time
import numpy as np


CALIBRATION_STRATEGIES = ("loo", "in_sample")
MIN_CV_IMAGES = 3


def shrunk_pixel_std(normal_images: np.ndarray, prior_weight: float, min_std: float) -> np.ndarray:
    """Per-pixel std that stays stable with only a few normal images.

    The unbiased per-pixel variance is shrunk toward the image-wide (median)
    variance, which counts as ``prior_weight`` virtual images, then floored
    at ``min_std`` (e.g. one 8-bit step, 1/255). With a single image there is
    no variance to estimate, so every pixel gets ``min_std``.
    """
    n = len(normal_images)
    if n > 1:
        var = np.var(normal_images, axis=0, ddof=1)
        dof = n - 1
        var = (dof * var + prior_weight * float(np.median(var))) / (dof + prior_weight)
    else:
        var = np.zeros(normal_images.shape[1:])
    return np.maximum(np.sqrt(var), min_std)


#: Below this a normalized score is left as it is; above it, it bends towards 1.
SOFT_KNEE = 0.75


def soft_clip(x: np.ndarray) -> np.ndarray:
    """Map linear scores to [0, 1) without a hard cap at 1.

    Negative values become 0 and values up to ``SOFT_KNEE`` stay unchanged.
    Above the knee the curve bends smoothly (same value and slope at the knee)
    towards 1 without reaching it: a linear 1 maps to 0.875, 10 to 0.993. A hard
    ``clip(x, 0, 1)`` would give every strong anomaly the same score 1.0, so
    images could no longer be ranked (image AUROC) and the auto threshold
    could not sit between two of them. NaN stays NaN.
    """
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    r = 1.0 - SOFT_KNEE
    tail = 1.0 - r * r / (r + np.maximum(x - SOFT_KNEE, 0.0))
    return np.where(x <= SOFT_KNEE, x, tail)


@dataclass(frozen=True)
class ScoreScale:
    """Maps raw anomaly values to [0, 1] using statistics of normal images.

    The median of the normal raw values maps to 0 and their 99th percentile
    to ``1 / headroom`` (0.5 by default), so heatmaps and auto thresholds stay
    mid-range whatever the raw unit (distance, negative log-likelihood, ...).
    Values far above the normals approach 1 through ``soft_clip``.
    """

    offset: float
    spread: float
    headroom: float = 2.0

    @classmethod
    def fit(cls, raw_maps: List[np.ndarray], headroom: float = 2.0) -> "ScoreScale":
        vals = np.concatenate([np.asarray(m, dtype=float).ravel() for m in raw_maps])
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return cls(0.0, 1.0, float(headroom))
        offset = float(np.median(vals))
        spread = float(np.percentile(vals, 99)) - offset
        if spread <= 1e-12:
            spread = max(abs(offset) * 1e-3, 1e-6)
        return cls(offset, spread, float(headroom))

    def apply(self, raw: np.ndarray) -> np.ndarray:
        return soft_clip((np.asarray(raw, dtype=float) - self.offset) / (self.headroom * self.spread))


def _label_regions(mask: np.ndarray, connectivity: int = 8) -> Tuple[np.ndarray, int, np.ndarray]:
    """Label connected regions; returns ``(labels, count, area per label)`` (label 0 = background)."""
    from scipy import ndimage

    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labels, count = ndimage.label(np.asarray(mask, dtype=bool), structure=structure)
    return labels, count, np.bincount(labels.ravel(), minlength=count + 1)


def defect_mask(mask: np.ndarray, min_area: int = 20, connectivity: int = 8) -> np.ndarray:
    """Keep only connected regions of at least ``min_area`` pixels (the pixels ``extract_bboxes`` reports)."""
    labels, count, areas = _label_regions(mask, connectivity)
    keep = areas >= min_area
    keep[0] = False
    return keep[labels]


#: A region narrows to its focus pixels only when they are at least this share of
#: ``min_area``: a few stray pixels can lie off the defect (measured in TASKS.md).
FOCUS_SHARE = 0.75


def narrow_labels(labels: np.ndarray, count: int, focus: np.ndarray, min_area: int) -> np.ndarray:
    """``labels`` with each region cut down to its ``focus`` pixels, or left whole when those are too few."""
    focus = np.asarray(focus, dtype=bool)
    narrowed = np.bincount(labels[focus], minlength=count + 1) >= max(1.0, FOCUS_SHARE * min_area)
    narrowed[0] = False
    return np.where(narrowed[labels] & ~focus, 0, labels)


def extract_bboxes(
    mask: np.ndarray,
    min_area: int = 20,
    score_map: Optional[np.ndarray] = None,
    connectivity: int = 8,
    focus: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Return one bounding box per connected defect region, largest first.

    Regions smaller than ``min_area`` pixels are dropped, so scattered noise
    pixels do not add up to a defect. ``connectivity`` is 8 (diagonal
    neighbours touch) or 4. With ``score_map``, each box also gets the
    highest anomaly score inside its region as ``max_score``. With ``focus``,
    each region that counts is then narrowed to it (``narrow_labels``): still one box.
    """
    from scipy import ndimage

    labels, count, areas = _label_regions(mask, connectivity)
    if count == 0:
        return []
    found = areas  # whether a region counts is decided before narrowing
    if focus is not None:
        labels = narrow_labels(labels, count, focus, min_area)
        areas = np.bincount(labels.ravel(), minlength=count + 1)

    boxes: List[Dict[str, Any]] = []
    for idx, slc in enumerate(ndimage.find_objects(labels), start=1):
        if found[idx] < min_area:
            continue
        area = int(areas[idx])
        ys, xs = slc
        box: Dict[str, Any] = {
            "x": int(xs.start),
            "y": int(ys.start),
            "w": int(xs.stop - xs.start),
            "h": int(ys.stop - ys.start),
            "area": area,
        }
        if score_map is not None:
            box["max_score"] = round(float(np.max(score_map[slc][labels[slc] == idx])), 6)
        boxes.append(box)
    return sorted(boxes, key=lambda b: (-b["area"], b["y"], b["x"]))


def region_score(amap: np.ndarray, min_area: int = 20, connectivity: int = 8) -> float:
    """Highest threshold at which a connected region of >= ``min_area`` pixels survives.

    This is the image-level score that matches the NG rule of ``detect``:
    the image is NG at threshold ``t`` exactly when ``region_score >= t``.
    Returns 0.0 when no region can reach ``min_area`` (e.g. a tiny image).
    """
    vals = np.unique(np.asarray(amap, dtype=float))
    if vals.size == 0 or not defect_mask(amap >= vals[0], min_area, connectivity).any():
        return 0.0
    lo, hi = 0, vals.size - 1  # invariant: a region survives at vals[lo]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if defect_mask(amap >= vals[mid], min_area, connectivity).any():
            lo = mid
        else:
            hi = mid - 1
    return float(vals[lo])


#: Up to this many normal maps, the auto threshold also covers a normal
#: distribution fitted to their region scores (see ``normal_bound``).
SMALL_CALIBRATION = 20
#: The least tail that bound leaves above it (when no false positives are allowed).
MIN_TAIL = 0.01


def normal_bound(scores: Sequence[float], allowed_fpr: float) -> Optional[float]:
    """Score a new normal image exceeds with probability ``max(allowed_fpr, MIN_TAIL)``, if few scores.

    Just above the highest of ``n`` normal scores, a new normal image scores
    higher with probability about ``1 / (n + 1)``: a quarter with three
    training images, far more than the allowed rate. With 2..SMALL_CALIBRATION
    scores this is the mean plus that upper quantile of a normal distribution
    times the (sample) standard deviation; None otherwise, where the scores
    themselves show the tail well enough (measured in TASKS.md).
    """
    if not 2 <= len(scores) <= SMALL_CALIBRATION:
        return None
    z = NormalDist().inv_cdf(1.0 - max(allowed_fpr, MIN_TAIL))
    return float(np.mean(scores) + z * np.std(scores, ddof=1))


def compute_auto_threshold(normal_maps: List[np.ndarray], min_area: int = 20, allowed_fpr: float = 0.0) -> float:
    """Smallest threshold at which the given normal score maps are judged OK.

    Every normal map is OK with ``allowed_fpr=0``; otherwise up to
    ``floor(allowed_fpr * n)`` of the ``n`` maps may be NG, so a few odd normal
    images do not drag the threshold up. Uses the ``region_score`` of the maps,
    so isolated hot pixels that could never form a defect of ``min_area`` pixels
    do not raise the threshold. With few maps it is raised to ``normal_bound``
    of the scores that must be OK. Clipped to [0.05, 0.99].
    """
    if not 0.0 <= allowed_fpr < 1.0:
        raise ValueError(f"allowed_fpr must be in [0, 1): {allowed_fpr}")
    if len(normal_maps) == 0:
        return 0.5
    scores = sorted((region_score(np.nan_to_num(m, nan=0.0), min_area) for m in normal_maps), reverse=True)
    allowed_ng = int(np.floor(allowed_fpr * len(scores) + 1e-9))
    threshold = scores[allowed_ng]
    if len(scores) <= SMALL_CALIBRATION:
        bound = normal_bound(scores[allowed_ng:], allowed_fpr)
        if bound is not None:
            threshold = max(threshold, bound)
    return round(float(np.clip(threshold + 1e-6, 0.05, 0.99)), 6)


@dataclass
class VisualMethodMetadata:
    id: str
    category: str
    name_ja: str
    name_en: str
    summary_ja: str
    summary_en: str
    algorithm_ja: str
    algorithm_en: str
    pros_ja: List[str]
    pros_en: List[str]
    cons_ja: List[str]
    cons_en: List[str]
    default_params: Dict[str, Any] = field(default_factory=dict)
    # A few words on what the method is good for, shown under its name in the guide.
    tag_ja: str = ""
    tag_en: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "name": {"ja": self.name_ja, "en": self.name_en},
            "tag": {"ja": self.tag_ja, "en": self.tag_en},
            "summary": {"ja": self.summary_ja, "en": self.summary_en},
            "algorithm": {"ja": self.algorithm_ja, "en": self.algorithm_en},
            "pros": {"ja": self.pros_ja, "en": self.pros_en},
            "cons": {"ja": self.cons_ja, "en": self.cons_en},
            "default_params": self.default_params,
        }


def clean_map(amap: np.ndarray) -> np.ndarray:
    """``amap`` with NaN -> 0 and values clipped to [0, 1]."""
    return np.clip(np.nan_to_num(np.asarray(amap, dtype=float), nan=0.0), 0.0, 1.0)


def peak_position(amap: np.ndarray) -> Optional[Tuple[int, int]]:
    """``(y, x)`` of the most anomalous pixel; None when nothing stands out at all."""
    amap = np.asarray(amap)
    if amap.size == 0 or not amap.max() > 0:
        return None
    y, x = np.unravel_index(int(amap.argmax()), amap.shape)
    return int(y), int(x)


class VisualAnomalyDetectorBase(ABC):
    METADATA: VisualMethodMetadata
    #: What scores compare with: "position" (statistics of all normal images at each place),
    #: "color" (the colours of all normal images, wherever they are) or
    #: "nearest" (the closest place of a single normal image, see ``nearest_normal``).
    COMPARES = "position"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        merged = dict(self.METADATA.default_params)
        if params:
            merged.update(params)
        self.params = merged

    @abstractmethod
    def fit(self, normal_images: np.ndarray) -> "VisualAnomalyDetectorBase":
        """Fit on normal RGB images of shape (N, H, W, 3) scaled to [0, 1]."""

    @abstractmethod
    def score_map(self, image: np.ndarray) -> np.ndarray:
        """Return normalized anomaly heatmap of shape (H, W) in [0, 1]."""

    def anomaly_map(self, image: np.ndarray) -> np.ndarray:
        """``clean_map`` of the ``score_map``."""
        return clean_map(self.score_map(image))

    def anomaly_maps(self, images: np.ndarray) -> List[np.ndarray]:
        """``anomaly_map`` of every image; methods that batch well (CNN) override this."""
        return [self.anomaly_map(im) for im in images]

    def focus_masks(self, images: np.ndarray, maps: Sequence[np.ndarray]) -> List[Optional[np.ndarray]]:
        """Per image, the pixels its defect regions narrow to (``refine.refine_regions``); None: as they are.

        ``maps`` are the images' ``anomaly_maps``.
        """
        return [None] * len(images)

    def nearest_normal(
        self, images: np.ndarray, maps: Sequence[np.ndarray]
    ) -> List[Optional[Dict[str, Any]]]:
        """Per image, the normal patch its most anomalous place (the peak of its map) was compared with.

        ``{"index": training image, "box": [x, y, w, h] in it, "at": [x, y, w, h] in the image}``;
        None when nothing stands out, or for methods that compare with all normal images at once.
        """
        return [None] * len(images)

    def calibrate(
        self,
        normal_images: np.ndarray,
        min_area: int = 20,
        allowed_fpr: float = 0.0,
    ) -> "VisualAnomalyDetectorBase":
        """Set ``auto_threshold_`` from normal images (call after ``fit``).

        The threshold is the smallest one at which every given normal image is
        judged OK with ``min_defect_area=min_area`` (see ``compute_auto_threshold``).
        """
        self._set_calibration([self.anomaly_map(im) for im in normal_images], "external", 1, min_area, allowed_fpr)
        return self

    def _set_calibration(
        self, maps: List[np.ndarray], strategy: str, folds: int, min_area: int, allowed_fpr: float
    ) -> None:
        """The auto threshold from the ``maps`` of the normal images, and how they were made."""
        self.calibration_maps_ = maps
        self.auto_threshold_ = compute_auto_threshold(maps, min_area=min_area, allowed_fpr=allowed_fpr)
        self.calibration_ = {
            "strategy": strategy, "folds": folds, "n_images": len(maps), "min_area": int(min_area),
            "allowed_fpr": float(allowed_fpr),
        }

    def fit_calibrate(
        self,
        normal_images: np.ndarray,
        strategy: str = "loo",
        min_area: int = 20,
        max_folds: int = 10,
        allowed_fpr: float = 0.0,
    ) -> "VisualAnomalyDetectorBase":
        """Fit on all normal images and set ``auto_threshold_`` from held-out score maps.

        ``strategy="loo"`` scores every image with a model that did not see it
        (leave-one-out, or k-fold with ``max_folds`` folds for large sets), which
        avoids the optimistic, too-low threshold of in-sample calibration.
        ``strategy="in_sample"`` scores the training images themselves.
        Fewer than ``MIN_CV_IMAGES`` images fall back to ``in_sample``.
        """
        if strategy not in CALIBRATION_STRATEGIES:
            raise ValueError(f"Unknown calibration strategy: {strategy} (use one of {CALIBRATION_STRATEGIES})")
        n = len(normal_images)

        if strategy == "in_sample" or n < MIN_CV_IMAGES:
            self.fit(normal_images).calibrate(normal_images, min_area=min_area, allowed_fpr=allowed_fpr)
            self.calibration_["strategy"] = "in_sample"
            return self

        k = max(2, min(n, int(max_folds)))
        maps = self._held_out_maps(normal_images, np.array_split(np.arange(n), k))

        self.fit(normal_images)
        self._set_calibration(maps, "loo" if k == n else "kfold", k, min_area, allowed_fpr)
        return self

    def _held_out_maps(self, normal_images: np.ndarray, folds: List[np.ndarray]) -> List[np.ndarray]:
        """Score map of every image from a model fitted without its fold, in image order.

        ``folds`` are consecutive index ranges. Methods with expensive per-image
        work (CNN features) override this to share that work across folds.
        """
        maps: List[np.ndarray] = []
        for held in folds:
            fold = type(self)(self.params).fit(np.delete(normal_images, held, axis=0))
            maps.extend(fold.anomaly_map(normal_images[i]) for i in held)
        return maps

    def detect(
        self,
        image: np.ndarray,
        score_threshold: Optional[float] = None,
        min_defect_area: int = 20,
    ) -> Dict[str, Any]:
        """Verdict on one image, with its defect regions as the GUI shows them (narrowed to ``focus_masks``)."""
        return self.detect_with_map(image, score_threshold, min_defect_area)[0]

    def detect_with_map(
        self,
        image: np.ndarray,
        score_threshold: Optional[float] = None,
        min_defect_area: int = 20,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """``detect``, and the anomaly map the verdict comes from."""
        t0 = time.perf_counter()
        amap = self.anomaly_map(image)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        thr = float(score_threshold) if score_threshold is not None else float(getattr(self, "auto_threshold_", 0.5))
        mask = amap >= thr
        bboxes = extract_bboxes(mask, min_area=min_defect_area, score_map=amap)
        if bboxes:
            focus = self.focus_masks(np.asarray(image)[None], [amap])[0]
            if focus is not None:
                bboxes = extract_bboxes(mask, min_area=min_defect_area, score_map=amap, focus=focus)
        is_ng = len(bboxes) > 0

        return {
            "method_id": self.METADATA.id,
            "is_anomaly": is_ng,
            "label": "NG" if is_ng else "OK",
            "max_score": round(float(amap.max()), 6),
            "mean_score": round(float(amap.mean()), 6),
            "applied_threshold": thr,
            "defect_area": int(sum(b["area"] for b in bboxes)),
            "bboxes": bboxes,
            "inference_ms": round(infer_ms, 2),
        }, amap
