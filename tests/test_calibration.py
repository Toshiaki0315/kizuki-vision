"""TDD tests for held-out (cross-validated) auto-threshold calibration."""
from __future__ import annotations

import numpy as np
import pytest

from methods.base import compute_auto_threshold
from methods.registry import discover_methods


def _normal_set(seed: int = 0, n: int = 4, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + rng.normal(0, 0.02, (n, size, size, 3)), 0, 1)


def _cls(method_id: str = "pixel_zscore"):
    return discover_methods()[method_id]


def test_fit_calibrate_loo_uses_held_out_score_maps():
    train = _normal_set(n=4)
    cls = _cls()
    det = cls().fit_calibrate(train, strategy="loo", min_area=15)
    maps = []
    for i in range(len(train)):
        fold = cls().fit(np.delete(train, i, axis=0))
        maps.append(np.clip(fold.score_map(train[i]), 0, 1))
    assert det.auto_threshold_ == pytest.approx(compute_auto_threshold(maps, min_area=15))
    assert det.calibration_ == {"strategy": "loo", "folds": 4, "n_images": 4, "min_area": 15, "allowed_fpr": 0.0}


def test_fit_calibrate_final_model_is_fit_on_all_images():
    train = _normal_set(n=4)
    det = _cls()().fit_calibrate(train, strategy="loo")
    ref = _cls()().fit(train)
    np.testing.assert_allclose(det.mean_, ref.mean_)


def test_fit_calibrate_returns_self():
    det = _cls()()
    assert det.fit_calibrate(_normal_set()) is det


def test_held_out_threshold_is_not_lower_than_in_sample():
    train = _normal_set(n=5)
    loo = _cls()().fit_calibrate(train, strategy="loo")
    ins = _cls()().fit_calibrate(train, strategy="in_sample")
    assert ins.calibration_["strategy"] == "in_sample"
    assert loo.auto_threshold_ >= ins.auto_threshold_


def test_in_sample_matches_fit_then_calibrate():
    train = _normal_set(n=4)
    a = _cls()().fit_calibrate(train, strategy="in_sample")
    b = _cls()().fit(train).calibrate(train)
    assert a.auto_threshold_ == pytest.approx(b.auto_threshold_)


def test_kfold_caps_number_of_fits():
    train = _normal_set(n=7)
    det = _cls()().fit_calibrate(train, strategy="loo", max_folds=3)
    assert det.calibration_ == {"strategy": "kfold", "folds": 3, "n_images": 7, "min_area": 20, "allowed_fpr": 0.0}


@pytest.mark.parametrize("n", [1, 2])
def test_too_few_images_falls_back_to_in_sample(n):
    det = _cls()().fit_calibrate(_normal_set(n=n), strategy="loo")
    assert det.calibration_ == {"strategy": "in_sample", "folds": 1, "n_images": n, "min_area": 20, "allowed_fpr": 0.0}


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="strategy"):
        _cls()().fit_calibrate(_normal_set(), strategy="bogus")


def test_fold_detectors_share_params():
    train = _normal_set(n=4)
    cls = _cls()
    a = cls({"scale": 3.0}).fit_calibrate(train)
    b = cls({"scale": 12.0}).fit_calibrate(train)
    assert a.auto_threshold_ >= b.auto_threshold_


def test_calibrate_records_external_strategy():
    train = _normal_set(n=4)
    det = _cls()().fit(train).calibrate(_normal_set(seed=5, n=2))
    assert det.calibration_ == {"strategy": "external", "folds": 1, "n_images": 2, "min_area": 20, "allowed_fpr": 0.0}


@pytest.mark.parametrize("method_id", list(discover_methods().keys()))
def test_every_method_supports_loo(method_id):
    det = _cls(method_id)().fit_calibrate(_normal_set(n=3), strategy="loo")
    assert 0.05 <= det.auto_threshold_ <= 0.99
    assert det.calibration_["strategy"] == "loo"


@pytest.mark.parametrize("strategy,n", [("loo", 4), ("in_sample", 4), ("loo", 2)])
def test_calibration_maps_are_kept_for_the_gui(strategy, n):
    """The GUI recomputes the auto threshold for any min area from these maps."""
    train = _normal_set(n=n)
    det = _cls()().fit_calibrate(train, strategy=strategy, min_area=15)
    assert len(det.calibration_maps_) == n
    assert all(m.shape == train.shape[1:3] for m in det.calibration_maps_)
    assert det.auto_threshold_ == pytest.approx(compute_auto_threshold(det.calibration_maps_, min_area=15))


def test_fit_calibrate_gets_held_out_maps_from_an_overridable_hook():
    from methods.pixel_zscore import PixelZscoreDetector

    seen = {}

    class Hooked(PixelZscoreDetector):
        def _held_out_maps(self, normal_images, folds):
            seen["folds"] = [list(f) for f in folds]
            return [np.zeros(normal_images.shape[1:3]) for _ in normal_images]

    rng = np.random.default_rng(0)
    imgs = np.clip(0.5 + rng.normal(0, 0.02, (4, 8, 8, 3)), 0, 1)
    det = Hooked().fit_calibrate(imgs)
    assert seen["folds"] == [[0], [1], [2], [3]]
    assert det.auto_threshold_ == 0.05  # all-zero held-out maps -> lowest threshold
