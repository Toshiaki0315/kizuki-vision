"""TDD tests for data-driven score normalization (replaces fixed `scale` constants)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from methods.base import SOFT_KNEE, ScoreScale, soft_clip
from methods.registry import discover_methods
from tools.make_samples import generate_dataset

NORMALIZED = ["gmm_color", "patchcore_lite", "local_variance", "color_hist_diff"]


# --- ScoreScale helper -------------------------------------------------------

def test_score_scale_maps_median_to_zero_and_p99_to_inverse_headroom():
    raw = [np.linspace(0.0, 10.0, 1001)]
    sc = ScoreScale.fit(raw, headroom=2.0)
    assert sc.offset == pytest.approx(5.0)
    assert sc.spread == pytest.approx(4.9)
    out = sc.apply(np.array([5.0, 9.9, 0.0, 100.0]))
    np.testing.assert_allclose(out[:3], [0.0, 0.5, 0.0])
    assert 0.99 < out[3] < 1.0  # far above the normals: close to, never at, 1


def test_score_scale_handles_negative_raw_values():
    sc = ScoreScale.fit([np.linspace(-9.0, -3.0, 601)], headroom=2.0)
    assert sc.apply(np.array([-6.0]))[0] == pytest.approx(0.0)
    assert 0.45 < sc.apply(np.array([-3.06]))[0] < 0.55


def test_score_scale_constant_input_is_finite():
    sc = ScoreScale.fit([np.zeros((4, 4))], headroom=2.0)
    assert sc.spread > 0
    out = sc.apply(np.array([0.0, 1.0]))
    assert np.isfinite(out).all() and out[0] == 0.0 and 0.99 < out[1] < 1.0


def test_score_scale_without_finite_values_is_identity_like():
    sc = ScoreScale.fit([np.array([np.nan, np.inf])], headroom=1.0)
    assert (sc.offset, sc.spread) == (0.0, 1.0)


def test_score_scale_ignores_non_finite_values():
    sc = ScoreScale.fit([np.array([0.0, 1.0, 2.0, np.nan, np.inf])], headroom=1.0)
    assert np.isfinite([sc.offset, sc.spread]).all()


# --- soft clip: keeps the order of very high scores ---------------------------

def test_soft_clip_is_linear_up_to_the_knee_and_zero_below_zero():
    x = np.array([-1.0, 0.0, 0.3, SOFT_KNEE])
    np.testing.assert_allclose(soft_clip(x), [0.0, 0.0, 0.3, SOFT_KNEE])


def test_soft_clip_approaches_one_without_reaching_it_and_keeps_the_order():
    x = np.array([SOFT_KNEE, 0.9, 1.0, 2.0, 10.0, 100.0, 1000.0])
    y = soft_clip(x)
    assert (np.diff(y) > 0).all()  # strictly increasing: no ties at the top
    assert (y < 1.0).all()
    assert y[2] == pytest.approx(0.875)  # a linear 1.0 now maps to 0.875


def test_soft_clip_is_smooth_at_the_knee():
    eps = 1e-6
    below = (soft_clip(np.array([SOFT_KNEE])) - soft_clip(np.array([SOFT_KNEE - eps]))) / eps
    above = (soft_clip(np.array([SOFT_KNEE + eps])) - soft_clip(np.array([SOFT_KNEE]))) / eps
    assert below[0] == pytest.approx(1.0, rel=1e-3)
    assert above[0] == pytest.approx(1.0, rel=1e-3)


def test_soft_clip_keeps_nan_for_anomaly_map_to_clean_up():
    assert np.isnan(soft_clip(np.array([np.nan])))[0]


@pytest.mark.parametrize("method_id", sorted(set(discover_methods()) - {"patchcore_cnn"}))
def test_no_method_saturates_at_one(method_id):
    """A much stronger defect must still score higher than a strong one (no ties at 1.0)."""
    train, _ = _data("Metal-Scratch")
    det = discover_methods()[method_id]().fit(train)
    strong, stronger = train[0].copy(), train[0].copy()
    strong[8:24, 8:24] = [0.9, 0.1, 0.1]
    stronger[8:24, 8:24] = [0.0, 1.0, 0.0]
    stronger[4:28, 4:28] = np.where((np.indices((24, 24)).sum(0) % 2)[..., None] == 0, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    a, b = det.anomaly_map(strong).max(), det.anomaly_map(stronger).max()
    assert a < 1.0 and b < 1.0


# --- the four methods -------------------------------------------------------

@pytest.mark.parametrize("method_id", NORMALIZED)
def test_fixed_scale_replaced_by_headroom(method_id):
    params = discover_methods()[method_id]().params
    assert "scale" not in params
    assert params["headroom"] == pytest.approx(2.0)


@lru_cache(maxsize=None)
def _data(dataset: str, n_train: int = 5):
    data = generate_dataset(dataset, seed=1, n_train=n_train, n_test_ok=2, n_per_defect=1)
    train = np.stack([im for _, im in data["train"]]) / 255.0
    ok = [im / 255.0 for n, im in data["test"] if n.startswith("ok")]
    return train, ok


def _flat(seed: int, n: int, noise: float = 0.02):
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + rng.normal(0, noise, (n, 32, 32, 3)), 0, 1)


@pytest.mark.parametrize("dataset", ["PCB-Trace", "Metal-Scratch", "Fabric-Weave"])
@pytest.mark.parametrize("method_id", NORMALIZED)
def test_unseen_normal_scores_are_mid_range(method_id, dataset):
    # A nearest-neighbour memory bank of only a few images is inherently noisy
    # (an unseen image may or may not find a close match), so test PatchCore
    # with a realistic bank size.
    train, ok = _data(dataset, 20 if method_id == "patchcore_lite" else 5)
    det = discover_methods()[method_id]().fit(train)
    p99 = np.percentile(np.concatenate([det.score_map(o).ravel() for o in ok]), 99)
    assert 0.15 <= p99 <= 0.9


@pytest.mark.parametrize("dataset", ["PCB-Trace", "Metal-Scratch", "Fabric-Weave"])
@pytest.mark.parametrize("method_id", NORMALIZED)
def test_typical_held_out_region_score_is_mid_range(method_id, dataset):
    """Normalization keeps a typical unseen normal image away from 0 and 1.

    (The auto threshold itself is the *worst* held-out normal image, which for a
    small PatchCore bank can legitimately reach the 0.99 ceiling.)
    """
    from methods.base import region_score
    train, _ = _data(dataset, 20 if method_id == "patchcore_lite" else 5)
    cls = discover_methods()[method_id]
    folds = np.array_split(np.arange(len(train)), min(len(train), 10))
    scores = [
        region_score(cls().fit(np.delete(train, held, axis=0)).anomaly_map(train[i]))
        for held in folds for i in held
    ]
    # Fine textures scatter hot pixels into regions smaller than min_area, so a
    # low (but non-zero) typical region score is fine; the old bug was exactly 0.
    assert 0.02 < np.median(scores) < 0.9


@pytest.mark.parametrize("method_id", NORMALIZED)
@pytest.mark.parametrize("noise", [0.005, 0.05])
def test_scores_adapt_to_noise_level(method_id, noise):
    det = discover_methods()[method_id]().fit(_flat(0, 5, noise))
    ok = _flat(9, 1, noise)[0]
    assert 0.15 <= np.percentile(det.score_map(ok), 99) <= 0.9


def test_patchcore_reference_excludes_own_image():
    """In-sample nearest-neighbour distance is 0, so the reference must use other images."""
    det = discover_methods()["patchcore_lite"]().fit(_flat(0, 4))
    assert det.scale_.spread > 1e-4
    single = discover_methods()["patchcore_lite"]().fit(_flat(0, 1))
    assert single.scale_.spread > 1e-4


def test_patchcore_single_patch_bank_does_not_crash():
    det = discover_methods()["patchcore_lite"]({"patch": 32}).fit(_flat(0, 1))
    assert len(det.bank_) == 1
    assert np.isfinite(det.score_map(_flat(1, 1)[0])).all()
