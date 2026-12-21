"""TDD tests for narrowing a CNN method's defect regions (methods/refine.py)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from methods import refine
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata, defect_mask


def _meta(mid):
    return VisualMethodMetadata(
        id=mid, category="test", name_ja=mid, name_en=mid, summary_ja="", summary_en="",
        algorithm_ja="", algorithm_en="", pros_ja=[], pros_en=[], cons_ja=[], cons_en=[], default_params={},
    )


class _Diff(VisualAnomalyDetectorBase):
    """Difference to the mean normal image, blurred by ``sigma`` (a wide hill when large)."""
    METADATA = _meta("diff")
    sigma = 0.0

    def fit(self, normal_images):
        self.mean_ = normal_images.mean(axis=0)
        ref = [self._raw(im) for im in normal_images]
        self.scale_ = ScoreScale.fit(ref, 2.0)
        return self

    def _raw(self, image):
        d = np.abs(image - self.mean_).mean(axis=-1)
        return gaussian_filter(d, self.sigma) if self.sigma else d

    def score_map(self, image):
        return self.scale_.apply(self._raw(image))


class _Wide(_Diff):
    METADATA = _meta("wide")
    sigma = 4.0


def _normals(n=10, h=40, w=40, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + rng.normal(0, 0.01, (n, h, w, 3)), 0, 1)


# --- refine_regions -------------------------------------------------------------

def test_a_region_keeps_only_its_focus_pixels():
    mask = np.zeros((10, 10), bool)
    mask[1:5, 1:5] = True                 # region A, 16 px
    mask[6:9, 6:9] = True                 # region B, 9 px, no focus inside
    focus = np.zeros((10, 10), bool)
    focus[2:4, 2:4] = True                # inside A
    focus[0, 9] = True                    # outside every region: ignored
    out = refine.refine_regions(mask, focus, min_area=5)  # 4 focus pixels >= 0.75 * 5
    assert out[2:4, 2:4].all() and out[1:5, 1:5].sum() == 4
    assert out[6:9, 6:9].all()            # nothing to narrow it with: kept whole
    assert not out[0, 9]


def test_a_region_with_too_few_focus_pixels_stays_whole():
    """A few stray pixels say little about where the defect is: they would move the mark off it."""
    mask = np.zeros((10, 10), bool)
    mask[1:7, 1:7] = True
    focus = np.zeros((10, 10), bool)
    focus[1, 1:4] = True                  # 3 px
    assert refine.refine_regions(mask, focus, min_area=4).sum() == 3
    assert (refine.refine_regions(mask, focus, min_area=5) == mask).all()


def test_without_focus_the_mask_is_unchanged():
    mask = np.zeros((6, 6), bool)
    mask[1:3, 1:3] = True
    assert (refine.refine_regions(mask, None, min_area=1) == mask).all()


def test_detect_reports_the_narrowed_regions():
    """The single-image result (the CLI) shows the same regions as the GUI."""
    imgs = _normals()
    det = _WideRefined().fit_calibrate(imgs, min_area=10)
    plain = _Wide().fit_calibrate(imgs, min_area=10)
    defect = imgs[0].copy()
    defect[10:16, 10:16] = 0.9
    res, whole = det.detect(defect, min_defect_area=10), plain.detect(defect, min_defect_area=10)
    assert res["label"] == whole["label"] == "NG" and res["max_score"] == whole["max_score"]
    assert 30 <= res["defect_area"] < 80 < whole["defect_area"]
    regions = defect_mask(det.anomaly_map(defect) >= det.auto_threshold_, 10)
    narrowed = refine.refine_regions(regions, det.focus_masks(defect[None])[0], 10)
    assert res["defect_area"] == narrowed.sum()


# --- synthetic_defect -------------------------------------------------------------

def test_synthetic_defect_changes_only_its_mask():
    img = _normals(1, 64, 64)[0]
    out, mask = refine.synthetic_defect(img, np.random.default_rng(3))
    assert out.shape == img.shape and mask.shape == img.shape[:2]
    assert 10 <= mask.sum() <= 64
    assert np.array_equal(out[~mask], img[~mask])
    assert np.abs(out[mask] - img[mask]).mean() > 0.05
    out2, mask2 = refine.synthetic_defect(img, np.random.default_rng(3))
    assert np.array_equal(out, out2) and np.array_equal(mask, mask2)


def test_synthetic_defect_lands_on_the_part_not_the_table():
    img = np.full((64, 64, 3), 0.2)
    yy, xx = np.mgrid[0:64, 0:64]
    part = (np.abs(yy - 32) < 8) & (np.abs(xx - 32) < 22)
    img[part] = 0.8 + 0.05 * np.sin(xx[part])[:, None]
    for seed in range(10):
        _, mask = refine.synthetic_defect(img, np.random.default_rng(seed))
        assert mask[part].sum() >= 0.6 * mask.sum()


# --- choose_refiner -----------------------------------------------------------------

def test_picks_a_refiner_when_the_detector_is_wide():
    choice, scores = refine.choose_refiner(
        lambda imgs: _Wide().fit_calibrate(imgs, min_area=10), _normals(), min_area=10,
        allowed_fpr=0.0, seed=0, candidates=("pixel_zscore",),
    )
    assert choice == "pixel_zscore"
    assert scores["pixel_zscore"] > scores["none"] + refine.MARGIN


class _Blind(_Diff):
    """Flags nothing: narrowing with it keeps every region as it is."""
    METADATA = _meta("blind")

    def score_map(self, image):
        return np.zeros(image.shape[:2])


def test_keeps_the_regions_when_no_refiner_does_better(monkeypatch):
    from methods import registry
    monkeypatch.setattr(registry, "discover_methods", lambda: {"blind": _Blind})
    choice, scores = refine.choose_refiner(
        lambda imgs: _Wide().fit_calibrate(imgs, min_area=10), _normals(), min_area=10,
        allowed_fpr=0.0, seed=0, candidates=("blind",),
    )
    assert choice is None
    assert scores["blind"] == scores["none"] < 0.5


def test_too_few_images_choose_nothing():
    calls = []
    choice, scores = refine.choose_refiner(
        lambda imgs: calls.append(1), _normals(refine.MIN_IMAGES - 1), min_area=10, allowed_fpr=0.0, seed=0,
    )
    assert (choice, scores, calls) == (None, {}, [])


# --- RefinedLocalization ----------------------------------------------------------

class _WideRefined(refine.RefinedLocalization, _Wide):
    METADATA = VisualMethodMetadata(**{**_meta("wide_refined").__dict__, "default_params": {"refine": True}})


def test_fit_calibrate_chooses_and_fits_the_refiner_on_every_image():
    imgs = _normals()
    det = _WideRefined().fit_calibrate(imgs, min_area=10)
    assert det.refine_["method"] in refine.CANDIDATES
    assert det.refine_["scores"]["none"] < det.refine_["scores"][det.refine_["method"]]
    defect = imgs[0].copy()
    defect[10:16, 10:16] = 0.9
    focus = det.focus_masks(np.stack([defect, imgs[1]]))
    assert focus[0].shape == (40, 40) and focus[0][10:16, 10:16].mean() > 0.8
    assert focus[0].sum() < 80
    # The detector's own maps and threshold do not change.
    plain = _Wide().fit_calibrate(imgs, min_area=10)
    assert det.auto_threshold_ == plain.auto_threshold_


def test_refine_off_gives_no_focus():
    det = _WideRefined({"refine": False}).fit_calibrate(_normals(), min_area=10)
    assert det.refine_ is None
    assert det.focus_masks(_normals(2)) == [None, None]


def test_other_detectors_give_no_focus():
    assert _Wide().fit(_normals()).focus_masks(_normals(3)) == [None, None, None]


@pytest.mark.parametrize("mid", ["patchcore_cnn", "padim_cnn"])
def test_the_cnn_methods_refine_by_default(mid):
    pytest.importorskip("torch")
    from methods.registry import discover_methods
    cls = discover_methods()[mid]
    assert cls.METADATA.default_params["refine"] is True
    assert issubclass(cls, refine.RefinedLocalization)
