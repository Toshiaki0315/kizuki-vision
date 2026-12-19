"""TDD tests for pixel_zscore's variance estimate with few training images."""
from __future__ import annotations

import numpy as np
import pytest

from methods.pixel_zscore import PixelZscoreDetector


def _normal_set(seed: int = 0, n: int = 3, size: int = 32, quantize: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    imgs = np.clip(0.5 + rng.normal(0, 0.02, (n, size, size, 3)), 0, 1)
    return np.round(imgs * 255) / 255 if quantize else imgs


def test_default_params_expose_variance_settings():
    p = PixelZscoreDetector().params
    assert p["std_prior_weight"] == pytest.approx(4.0)
    assert p["min_std"] == pytest.approx(1 / 255, rel=1e-3)


def test_std_is_shrunk_toward_pooled_std():
    train = _normal_set(n=3)
    det = PixelZscoreDetector().fit(train)
    v = np.var(train, axis=0, ddof=1)
    pooled = np.median(v)
    expected = np.sqrt((2 * v + 4.0 * pooled) / (2 + 4.0))
    np.testing.assert_allclose(det.std_, np.maximum(expected, 1 / 255), rtol=1e-6)


def test_zero_prior_weight_gives_unbiased_per_pixel_std():
    train = _normal_set(n=5, quantize=False)
    det = PixelZscoreDetector({"std_prior_weight": 0.0, "min_std": 0.0}).fit(train)
    np.testing.assert_allclose(det.std_, np.std(train, axis=0, ddof=1), rtol=1e-6)


def test_identical_pixels_do_not_get_near_zero_std():
    train = _normal_set(n=2)
    train[:, :4, :4] = 0.5  # same value in every image -> per-pixel variance 0
    det = PixelZscoreDetector().fit(train)
    assert det.std_[:4, :4].min() >= 1 / 255 - 1e-9
    assert det.std_[:4, :4].min() > 0.25 * np.median(det.std_)


def test_constant_training_images_use_min_std_floor():
    train = np.full((3, 8, 8, 3), 0.5)
    det = PixelZscoreDetector().fit(train)
    np.testing.assert_allclose(det.std_, 1 / 255)
    img = train[0].copy()
    img[0, 0] = 0.5 + 3 / 255
    smap = det.score_map(img)
    assert smap[0, 0] == pytest.approx(3 / float(det.params["scale"]))
    assert smap[1:, 1:].max() == 0.0


def test_single_training_image_is_supported():
    train = _normal_set(n=1)
    det = PixelZscoreDetector().fit(train)
    np.testing.assert_allclose(det.std_, 1 / 255)
    assert det.score_map(train[0]).max() == 0.0


def test_loo_threshold_not_saturated_with_three_images():
    train = _normal_set(n=3)
    det = PixelZscoreDetector().fit_calibrate(train, strategy="loo")
    assert det.auto_threshold_ < 0.9


def test_few_images_normal_test_image_does_not_saturate():
    train = _normal_set(n=3)
    ok = _normal_set(seed=99, n=1)[0]
    det = PixelZscoreDetector().fit_calibrate(train, strategy="loo")
    res = det.detect(ok)
    assert res["max_score"] < 0.9
    assert res["label"] == "OK"
    ng = ok.copy()
    ng[8:24, 8:24] = [0.95, 0.05, 0.05]
    assert det.detect(ng)["label"] == "NG"
