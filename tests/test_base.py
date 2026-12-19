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
    from methods.base import defect_mask, region_score
    rng = np.random.default_rng(1)
    maps = [np.clip(rng.normal(0.3, 0.05, (16, 16)), 0, 1) for _ in range(3)]
    thr = compute_auto_threshold(maps, min_area=20)
    assert thr == pytest.approx(max(region_score(m, 20) for m in maps), abs=2e-6)
    # every normal map is judged OK at the threshold
    assert not any(defect_mask(m >= thr, 20).any() for m in maps)


def test_auto_threshold_depends_on_min_area():
    rng = np.random.default_rng(2)
    maps = [np.clip(rng.normal(0.3, 0.05, (16, 16)), 0, 1) for _ in range(3)]
    assert compute_auto_threshold(maps, min_area=5) >= compute_auto_threshold(maps, min_area=40)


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
