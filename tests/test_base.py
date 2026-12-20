"""TDD tests for shared helpers and calibration in methods/base.py."""
from __future__ import annotations

import numpy as np
import pytest

from methods.base import compute_auto_threshold, extract_bboxes
from methods.registry import discover_methods


def _normal_set(seed: int = 0, n: int = 4, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + rng.normal(0, 0.02, (n, size, size, 3)), 0, 1)


# --- region_score / compute_auto_threshold ---------------------------------

def test_region_score_ignores_regions_below_min_area():
    from methods.base import region_score
    amap = np.zeros((16, 16))
    amap[2:7, 2:7] = 0.8      # 25 px region
    amap[12, 12] = 0.95       # isolated hot pixel
    assert region_score(amap, min_area=20) == pytest.approx(0.8)
    assert region_score(amap, min_area=1) == pytest.approx(0.95)


def test_region_score_is_zero_when_image_is_smaller_than_min_area():
    from methods.base import region_score
    assert region_score(np.full((4, 4), 0.7), min_area=20) == 0.0


def test_region_score_uses_lowest_value_of_the_surviving_region():
    from methods.base import region_score
    amap = np.zeros((16, 16))
    amap[2:7, 2:7] = np.linspace(0.5, 0.9, 25).reshape(5, 5)
    # 20 strongest pixels of the block survive above its 6th-lowest value
    assert region_score(amap, min_area=20) == pytest.approx(np.sort(amap[2:7, 2:7].ravel())[5])


def test_auto_threshold_empty_input_falls_back_to_half():
    assert compute_auto_threshold([]) == 0.5


def test_auto_threshold_is_clipped_to_valid_range():
    assert compute_auto_threshold([np.zeros((8, 8))]) == pytest.approx(0.05)
    assert compute_auto_threshold([np.ones((8, 8))]) == pytest.approx(0.99)


def test_auto_threshold_is_just_above_worst_normal_region():
    from methods.base import SMALL_CALIBRATION, defect_mask, region_score
    rng = np.random.default_rng(1)
    # More maps than SMALL_CALIBRATION: no fitted bound, only the worst normal region.
    maps = [np.clip(rng.normal(0.3, 0.05, (16, 16)), 0, 1) for _ in range(SMALL_CALIBRATION + 1)]
    thr = compute_auto_threshold(maps, min_area=20)
    assert thr == pytest.approx(max(region_score(m, 20) for m in maps), abs=2e-6)
    # every normal map is judged OK at the threshold
    assert not any(defect_mask(m >= thr, 20).any() for m in maps)


def test_normal_bound_covers_the_tail_a_few_normal_scores_cannot_show():
    from methods.base import normal_bound
    from statistics import NormalDist
    scores = [0.173, 0.174, 0.181]
    m, sd = float(np.mean(scores)), float(np.std(scores, ddof=1))
    # The allowed false-positive rate is the tail left above the bound, at least 1 %.
    assert normal_bound(scores, 0.02) == pytest.approx(m + NormalDist().inv_cdf(0.98) * sd)
    assert normal_bound(scores, 0.0) == pytest.approx(m + NormalDist().inv_cdf(0.99) * sd)
    assert normal_bound(scores, 0.10) < normal_bound(scores, 0.02)
    # None with fewer than two scores (no spread) or enough of them to trust the highest.
    assert normal_bound([0.3], 0.02) is None
    assert normal_bound([0.3] * 21, 0.02) is None
    assert normal_bound([0.3] * 20, 0.02) == pytest.approx(0.3)


def test_few_normal_maps_lift_the_threshold_to_the_fitted_bound():
    from methods.base import normal_bound
    maps = _scored_maps([0.173, 0.174, 0.181])
    # Just above the highest of three would judge a quarter of new normal parts NG.
    thr = compute_auto_threshold(maps, min_area=9, allowed_fpr=0.02)
    assert thr == pytest.approx(normal_bound([0.181, 0.174, 0.173], 0.02) + 1e-6, abs=2e-6)
    assert thr > 0.181 + 1e-3
    # Still never below the highest normal region.
    tight = _scored_maps([0.5, 0.5, 0.5])
    assert compute_auto_threshold(tight, min_area=9) == pytest.approx(0.5, abs=2e-6)


def test_the_fitted_bound_leaves_out_the_normals_allowed_to_be_ng():
    from methods.base import normal_bound
    peaks = [0.2] * 9 + [0.95]
    # One of ten may be NG at 10 %: the 0.95 neither sets the threshold nor widens the spread.
    thr = compute_auto_threshold(_scored_maps(peaks), min_area=9, allowed_fpr=0.1)
    assert thr == pytest.approx(0.2, abs=2e-6)
    assert normal_bound([0.95] + [0.2] * 9, 0.1) > 0.5


def test_auto_threshold_depends_on_min_area():
    rng = np.random.default_rng(2)
    maps = [np.clip(rng.normal(0.3, 0.05, (16, 16)), 0, 1) for _ in range(3)]
    assert compute_auto_threshold(maps, min_area=5) >= compute_auto_threshold(maps, min_area=40)


def _scored_maps(peaks):
    """One 6x6 map per peak value with a 3x3 block at that value: region score = peak at min_area 9."""
    maps = []
    for v in peaks:
        m = np.full((6, 6), 0.1)
        m[1:4, 1:4] = v
        maps.append(m)
    return maps


#: 25 normal maps (more than SMALL_CALIBRATION): the threshold follows their region scores alone.
MANY = [0.1] * 15 + [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97]


def test_allowed_fpr_lets_that_share_of_normals_be_ng():
    from methods.base import defect_mask
    maps = _scored_maps(MANY)
    assert compute_auto_threshold(maps, min_area=9) == pytest.approx(0.97, abs=2e-6)
    assert compute_auto_threshold(maps, min_area=9, allowed_fpr=0.04) == pytest.approx(0.95, abs=2e-6)
    assert compute_auto_threshold(maps, min_area=9, allowed_fpr=0.06) == pytest.approx(0.95, abs=2e-6)
    assert compute_auto_threshold(maps, min_area=9, allowed_fpr=0.08) == pytest.approx(0.9, abs=2e-6)
    thr = compute_auto_threshold(maps, min_area=9, allowed_fpr=0.2)
    assert sum(defect_mask(m >= thr, 9).any() for m in maps) == 5  # exactly 20 % NG


def test_allowed_fpr_below_one_image_changes_only_the_fitted_bound():
    assert compute_auto_threshold(_scored_maps(MANY), 9, allowed_fpr=0.02) == compute_auto_threshold(_scored_maps(MANY), 9)
    few = _scored_maps([0.2, 0.25, 0.3])
    assert compute_auto_threshold(few, 9, allowed_fpr=0.2) < compute_auto_threshold(few, 9)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_allowed_fpr_must_be_a_rate(bad):
    with pytest.raises(ValueError):
        compute_auto_threshold(_scored_maps([0.5]), 9, allowed_fpr=bad)


def test_fit_calibrate_passes_the_allowed_fpr_on():
    from methods.pixel_zscore import PixelZscoreDetector
    rng = np.random.default_rng(3)
    imgs = np.clip(0.5 + rng.normal(0, 0.03, (10, 12, 12, 3)), 0, 1)
    imgs[0, 2:8, 2:8] = 0.95  # one odd normal image
    strict = PixelZscoreDetector().fit_calibrate(imgs, min_area=4)
    loose = PixelZscoreDetector().fit_calibrate(imgs, min_area=4, allowed_fpr=0.1)
    assert loose.auto_threshold_ < strict.auto_threshold_
    assert loose.calibration_["allowed_fpr"] == 0.1 and strict.calibration_["allowed_fpr"] == 0.0


# --- extract_bboxes ---------------------------------------------------------

def test_extract_bboxes_returns_empty_below_min_area():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:4, 2:4] = True
    assert extract_bboxes(mask, min_area=5) == []


def test_extract_bboxes_returns_enclosing_box():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:7] = True
    assert extract_bboxes(mask, min_area=1) == [{"x": 3, "y": 2, "w": 4, "h": 3, "area": 12}]


# --- calibrate (auto threshold wiring) --------------------------------------

def test_detect_without_calibration_uses_default_half():
    det = discover_methods()["pixel_zscore"]().fit(_normal_set())
    res = det.detect(_normal_set(seed=9, n=1)[0])
    assert res["applied_threshold"] == 0.5


def test_calibrate_sets_auto_threshold_from_normal_score_maps():
    train = _normal_set()
    det = discover_methods()["pixel_zscore"]().fit(train)
    returned = det.calibrate(train, min_area=10)
    assert returned is det
    expected = compute_auto_threshold([np.clip(det.score_map(im), 0, 1) for im in train], min_area=10)
    assert det.auto_threshold_ == pytest.approx(expected)
    assert det.calibration_["min_area"] == 10


def test_detect_uses_calibrated_threshold_and_manual_override_wins():
    train = _normal_set()
    det = discover_methods()["pixel_zscore"]().fit(train).calibrate(train)
    img = _normal_set(seed=9, n=1)[0]
    assert det.detect(img)["applied_threshold"] == pytest.approx(det.auto_threshold_)
    assert det.detect(img, score_threshold=0.42)["applied_threshold"] == pytest.approx(0.42)


def test_calibrate_default_min_area_matches_detect_default():
    train = _normal_set()
    det = discover_methods()["pixel_zscore"]().fit(train).calibrate(train)
    assert det.calibration_["min_area"] == 20


@pytest.mark.parametrize("method_id", list(discover_methods().keys()))
def test_calibrated_detector_flags_injected_defect(method_id: str):
    """With auto threshold, a clean normal image should not score above an obvious defect."""
    train = _normal_set(n=6)
    det = discover_methods()[method_id]().fit(train).calibrate(train)
    assert 0.05 <= det.auto_threshold_ <= 0.99
    ng = _normal_set(seed=7, n=1)[0]
    ng[10:22, 10:22] = [0.95, 0.05, 0.05]
    ok = _normal_set(seed=8, n=1)[0]
    assert det.detect(ng)["max_score"] >= det.detect(ok)["max_score"]


# --- shrunk_pixel_std -------------------------------------------------------

def test_shrunk_pixel_std_formula():
    from methods.base import shrunk_pixel_std
    imgs = _normal_set(n=3)
    v = np.var(imgs, axis=0, ddof=1)
    expected = np.sqrt((2 * v + 4.0 * np.median(v)) / (2 + 4.0))
    np.testing.assert_allclose(shrunk_pixel_std(imgs, prior_weight=4.0, min_std=0.0), expected, rtol=1e-6)


def test_shrunk_pixel_std_zero_weight_and_floor():
    from methods.base import shrunk_pixel_std
    imgs = _normal_set(n=5)
    np.testing.assert_allclose(
        shrunk_pixel_std(imgs, prior_weight=0.0, min_std=0.0), np.std(imgs, axis=0, ddof=1), rtol=1e-6
    )
    np.testing.assert_allclose(shrunk_pixel_std(np.full((3, 4, 4, 3), 0.5), 4.0, 0.01), 0.01)


def test_shrunk_pixel_std_single_image_uses_floor():
    from methods.base import shrunk_pixel_std
    out = shrunk_pixel_std(_normal_set(n=1), prior_weight=4.0, min_std=0.02)
    assert out.shape == (32, 32, 3)
    np.testing.assert_allclose(out, 0.02)


def test_anomaly_maps_defaults_to_one_map_per_image():
    from methods.pixel_zscore import PixelZscoreDetector
    rng = np.random.default_rng(0)
    det = PixelZscoreDetector().fit(np.clip(0.5 + rng.normal(0, 0.02, (3, 8, 8, 3)), 0, 1))
    imgs = np.clip(0.5 + rng.normal(0, 0.05, (2, 8, 8, 3)), 0, 1)
    maps = det.anomaly_maps(imgs)
    assert len(maps) == 2
    for img, m in zip(imgs, maps):
        np.testing.assert_array_equal(m, det.anomaly_map(img))
