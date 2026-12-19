"""TDD tests for padim_lite's noise-adaptive variance estimate."""
from __future__ import annotations

import numpy as np
import pytest

from methods.base import shrunk_pixel_std
from methods.padim_lite import PadimLiteDetector


def _normal_set(seed: int = 0, n: int = 3, size: int = 32, noise: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round(np.clip(0.5 + rng.normal(0, noise, (n, size, size, 3)), 0, 1) * 255) / 255


def test_default_params():
    p = PadimLiteDetector().params
    assert p["scale"] == pytest.approx(8.0)
    assert p["std_prior_weight"] == pytest.approx(4.0)
    assert p["min_std"] == pytest.approx(1 / 255)


def test_fit_uses_shrunk_pixel_std():
    train = _normal_set(n=4)
    det = PadimLiteDetector().fit(train)
    np.testing.assert_allclose(det.mean_, train.mean(axis=0))
    np.testing.assert_allclose(det.std_, shrunk_pixel_std(train, 4.0, 1 / 255))


def test_score_map_is_rms_channel_z_over_scale():
    train = _normal_set(n=4)
    det = PadimLiteDetector().fit(train)
    img = _normal_set(seed=5, n=1)[0]
    z = np.sqrt(np.mean(((img - det.mean_) / det.std_) ** 2, axis=-1))
    np.testing.assert_allclose(det.score_map(img), np.clip(z / 8.0, 0, 1))


@pytest.mark.parametrize("noise", [0.005, 0.02, 0.05])
@pytest.mark.parametrize("n", [3, 10])
def test_loo_threshold_is_noise_adaptive(noise, n):
    """Auto threshold should stay mid-range whatever the camera noise level."""
    det = PadimLiteDetector().fit_calibrate(_normal_set(n=n, noise=noise), strategy="loo")
    assert 0.1 <= det.auto_threshold_ <= 0.7


@pytest.mark.parametrize("n", [3, 10])
def test_loo_threshold_barely_changes_with_noise_level(n):
    thr = [
        PadimLiteDetector().fit_calibrate(_normal_set(n=n, noise=noise), strategy="loo").auto_threshold_
        for noise in (0.005, 0.02, 0.05)
    ]
    assert max(thr) - min(thr) < 0.1


@pytest.mark.parametrize("noise", [0.005, 0.02])
def test_detects_defect_without_false_alarm(noise):
    det = PadimLiteDetector().fit_calibrate(_normal_set(n=10, noise=noise), strategy="loo")
    ok = _normal_set(seed=42, n=1, noise=noise)[0]
    ng = ok.copy()
    ng[8:16, 8:16] = np.clip(ng[8:16, 8:16] + 0.1, 0, 1)
    assert det.detect(ok)["label"] == "OK"
    assert det.detect(ng)["label"] == "NG"
