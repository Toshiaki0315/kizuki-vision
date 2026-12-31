"""TDD tests for PaDiM with CNN features (methods/padim_cnn.py).

Like the PatchCore (CNN) tests these run on the CPU with randomly initialised
weights (tests/conftest.py), so no download is needed.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from methods import padim_cnn as pd  # noqa: E402
from methods import patchcore_cnn as pc  # noqa: E402
from methods.registry import discover_methods  # noqa: E402


def _normals(n=8, h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 0.5 + 0.15 * np.sin(xx / 3.0)[..., None]
    return np.clip(stripes + rng.normal(0, 0.02, (n, h, w, 3)), 0, 1)


def test_registered_with_bilingual_metadata():
    meta = discover_methods()["padim_cnn"].METADATA
    assert meta.category == "deep"
    assert meta.name_ja and meta.name_en and meta.algorithm_ja and meta.algorithm_en
    assert meta.pros_ja and meta.cons_ja and meta.pros_en and meta.cons_en
    # Importing the shared CNN code must not register PatchCore twice under another id.
    assert discover_methods()["patchcore_cnn"] is pc.PatchcoreCnnDetector


def test_map_has_the_image_shape_and_is_normalized():
    det = pd.PadimCnnDetector().fit(_normals())
    amap = det.anomaly_map(_normals(1, seed=9)[0])
    assert amap.shape == (48, 64)
    assert 0.0 <= amap.min() and amap.max() < 1.0


def test_defect_scores_higher_than_the_rest():
    det = pd.PadimCnnDetector().fit(_normals())
    img = _normals(1, seed=5)[0]
    img[16:32, 8:24] = [0.95, 0.1, 0.1]
    amap = det.anomaly_map(img)
    inside = amap[18:30, 10:22].mean()
    outside = np.percentile(amap[:, 44:], 95)
    assert inside > outside + 0.2, (inside, outside)


def test_gaussian_per_position_with_a_random_channel_subset():
    det = pd.PadimCnnDetector({"dims": 20}).fit(_normals())
    p, d = det.mean_.shape
    assert d == 20
    assert det.inv_cov_.shape == (p, d, d)
    assert len(set(det.channels_.tolist())) == 20  # distinct channels
    # Same seed, same channels.
    again = pd.PadimCnnDetector({"dims": 20}).fit(_normals(4, seed=3))
    assert det.channels_.tolist() == again.channels_.tolist()


def test_mahalanobis_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    mean = x.mean(0)
    cov = np.cov(x, rowvar=False) + 0.01 * np.eye(3)
    inv = np.linalg.inv(cov)
    q = rng.normal(size=(4, 1, 3))
    got = pd.mahalanobis(torch.tensor(q), torch.tensor(mean[None]), torch.tensor(inv[None])).numpy()
    want = np.sqrt(np.einsum("ni,ij,nj->n", q[:, 0] - mean, inv, q[:, 0] - mean))
    np.testing.assert_allclose(got[:, 0], want, rtol=1e-6)


def test_gaussian_fit_matches_numpy_covariance():
    rng = np.random.default_rng(1)
    feats = torch.tensor(rng.normal(size=(12, 2, 3, 4)))  # n, h, w, d
    mean, inv = pd.fit_gaussian(feats, eps=0.01)
    x = feats.numpy().reshape(12, 6, 4)
    for pos in range(6):
        cov = np.cov(x[:, pos], rowvar=False) + 0.01 * np.eye(4)
        np.testing.assert_allclose(mean[pos].numpy(), x[:, pos].mean(0), atol=1e-6)
        np.testing.assert_allclose(inv[pos].numpy(), np.linalg.inv(cov), rtol=1e-5, atol=1e-6)


def test_reference_scale_comes_from_images_left_out():
    # With in-sample distances the scale would be fit on images the Gaussian already saw.
    imgs = _normals(8)
    det = pd.PadimCnnDetector().fit(imgs)
    feats = det._features(imgs)
    folds = np.array_split(np.arange(8), pd.REF_FOLDS)
    held = []
    for f in folds:
        keep = np.setdiff1d(np.arange(8), f)
        mean, inv = pd.fit_gaussian(feats[keep], float(det.params["eps"]))
        held.append(pd.mahalanobis(feats[f].reshape(len(f), -1, feats.shape[-1]), mean, inv).numpy().ravel())
    expected = pd.ScoreScale.fit([np.concatenate(held)], float(det.params["headroom"]))
    assert det.scale_.offset == pytest.approx(expected.offset, rel=1e-5)
    assert det.scale_.spread == pytest.approx(expected.spread, rel=1e-5)


def test_held_out_maps_match_refitting_every_fold_on_the_final_score_scale():
    # Each fold refits the Gaussians without its images; all folds share the score
    # scale of the final model, so the auto threshold is set on the scale it is used with.
    imgs = _normals(6)
    folds = np.array_split(np.arange(6), 3)
    fast = pd.PadimCnnDetector()._held_out_maps(imgs, folds)
    final_scale = pd.PadimCnnDetector().fit(imgs).scale_
    slow = []
    for f in folds:
        keep = np.setdiff1d(np.arange(6), f)
        det = pd.PadimCnnDetector().fit(imgs[keep])
        det.scale_ = final_scale
        slow.extend(det.anomaly_map(imgs[i]) for i in f)
    for a, b in zip(fast, slow):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_fit_calibrate_runs_the_cnn_once_for_training(monkeypatch):
    calls = []
    real = pd.PadimCnnDetector._features
    monkeypatch.setattr(pd.PadimCnnDetector, "_features", lambda self, x: calls.append(len(x)) or real(self, x))
    pd.PadimCnnDetector({"refine": False}).fit_calibrate(_normals(6), min_area=4)
    assert calls == [6]
    calls.clear()
    det = pd.PadimCnnDetector().fit_calibrate(_normals(6), min_area=4)
    assert calls == [6, 12]  # and the synthetic defects to choose how to narrow the regions
    assert det._shared is None  # the features are not kept


def test_a_model_of_the_first_images_does_not_use_the_others():
    imgs = _normals(6)
    det = pd.PadimCnnDetector({"refine": False})
    det._held_out_maps(imgs, np.array_split(np.arange(6), 3))
    first, plain = det._fit_first(imgs, 4), pd.PadimCnnDetector().fit(imgs[:4])
    np.testing.assert_allclose(first.mean_.numpy(), plain.mean_.numpy(), atol=1e-6)


def test_fit_calibrate_gives_the_same_model_as_fit():
    imgs = _normals(6)
    a = pd.PadimCnnDetector().fit_calibrate(imgs, min_area=4)
    b = pd.PadimCnnDetector().fit(imgs)
    assert a.scale_ == b.scale_
    np.testing.assert_allclose(a.inv_cov_.numpy(), b.inv_cov_.numpy())


def test_batch_maps_match_one_image_at_a_time():
    det = pd.PadimCnnDetector().fit(_normals())
    imgs = _normals(3, seed=7)
    batch = det.anomaly_maps(imgs)
    for img, m in zip(imgs, batch):
        np.testing.assert_allclose(m, det.anomaly_map(img), atol=1e-5)
    assert det.anomaly_maps(imgs[:0]) == []


def test_few_training_images_still_fit():
    det = pd.PadimCnnDetector().fit(_normals(2))
    assert np.isfinite(det.anomaly_map(_normals(1, seed=4)[0])).all()


def test_sharpening_shrinks_the_detected_region_around_a_defect():
    from methods.base import defect_mask
    imgs = _normals(8, 64, 64)
    test = _normals(1, 64, 64, seed=21)[0]
    test[28:34, 28:34] = [0.95, 0.1, 0.1]
    areas = {}
    for r in (0, 1):
        det = pd.PadimCnnDetector({"sharpen_radius": r}).fit_calibrate(imgs, min_area=4)
        region = defect_mask(det.anomaly_map(test) >= det.auto_threshold_, 4)
        assert region[31, 31], r  # the defect is still found
        areas[r] = region.sum()
    assert areas[1] < areas[0]


def test_sharpening_is_on_by_default():
    assert pd.PadimCnnDetector().params["sharpen_radius"] >= 1
