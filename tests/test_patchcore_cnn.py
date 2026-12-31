"""TDD tests for PatchCore with CNN features (methods/patchcore_cnn.py).

conftest.py runs these on the CPU with randomly initialised weights, so they need
no download; the pretrained ImageNet weights are only used by the app.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from methods import patchcore_cnn as pc  # noqa: E402
from methods.base import VisualAnomalyDetectorBase  # noqa: E402
from methods.registry import discover_methods  # noqa: E402


def _normals(n=6, h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 0.5 + 0.15 * np.sin(xx / 3.0)[..., None]
    return np.clip(stripes + rng.normal(0, 0.02, (n, h, w, 3)), 0, 1)


def test_registered_with_bilingual_metadata():
    cls = discover_methods()["patchcore_cnn"]
    meta = cls.METADATA
    assert meta.category == "deep"
    assert meta.name_ja and meta.name_en and meta.algorithm_ja and meta.algorithm_en
    assert meta.pros_ja and meta.cons_ja and meta.pros_en and meta.cons_en


def test_map_has_the_image_shape_and_is_normalized():
    det = pc.PatchcoreCnnDetector().fit(_normals())
    amap = det.anomaly_map(_normals(1, seed=9)[0])
    assert amap.shape == (48, 64)
    assert 0.0 <= amap.min() and amap.max() <= 1.0


def test_defect_scores_higher_than_the_rest():
    det = pc.PatchcoreCnnDetector().fit(_normals())
    img = _normals(1, seed=5)[0]
    img[16:32, 8:24] = [0.95, 0.1, 0.1]
    amap = det.anomaly_map(img)
    inside = amap[18:30, 10:22].mean()
    # Far from the defect (the CNN's receptive field spreads it to the neighbours).
    outside = np.percentile(amap[:, 44:], 95)
    assert inside > outside + 0.2, (inside, outside)


def test_feature_grid_follows_the_cnn_input_size():
    det = pc.PatchcoreCnnDetector({"input_size": 128})
    feats = det._features(_normals(2))
    # long side 128 -> 128 x 96 input -> stride 8 grid of 16 x 12, layer2 + layer3 channels
    assert tuple(feats.shape) == (2, 12, 16, 384)


def test_held_out_maps_match_refitting_every_fold_without_coreset():
    imgs = _normals(5)
    folds = np.array_split(np.arange(5), 3)
    params = {"coreset_ratio": 1.0}
    fast = pc.PatchcoreCnnDetector(params)._held_out_maps(imgs, folds)
    slow = VisualAnomalyDetectorBase._held_out_maps(pc.PatchcoreCnnDetector(params), imgs, folds)
    assert len(fast) == len(slow) == 5
    for a, b in zip(fast, slow):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_fit_calibrate_reuses_features(monkeypatch):
    calls = []
    real = pc.PatchcoreCnnDetector._features

    def counting(self, images):
        calls.append(len(images))
        return real(self, images)

    monkeypatch.setattr(pc.PatchcoreCnnDetector, "_features", counting)
    det = pc.PatchcoreCnnDetector({"refine": False}).fit_calibrate(_normals(6))
    assert calls == [6]  # once for all folds and the final fit
    assert len(det.calibration_maps_) == 6
    assert 0.05 <= det.auto_threshold_ <= 0.99
    # Choosing how to narrow the regions only adds the 12 synthetic defects.
    calls.clear()
    det = pc.PatchcoreCnnDetector().fit_calibrate(_normals(6))
    assert calls == [6, 12]
    assert det._shared is None  # the features are not kept
    assert set(det.refine_["scores"]) == {"none", "pca_patch", "padim_lite", "pixel_zscore"}


def test_a_model_of_the_first_images_never_holds_the_others():
    imgs = _normals(6)
    det = pc.PatchcoreCnnDetector({"coreset_ratio": 1.0, "refine": False})
    det._held_out_maps(imgs, np.array_split(np.arange(6), 3))
    shared = det._fit_first(imgs, 4)
    assert set(shared.owner_.tolist()) == {0, 1, 2, 3}
    # The same as fitting on them, features taken from the calibration or not.
    plain = pc.PatchcoreCnnDetector({"coreset_ratio": 1.0})._fit_first(imgs, 4)
    probe = _normals(1, seed=9)[0]
    np.testing.assert_allclose(shared.anomaly_map(probe), plain.anomaly_map(probe), atol=1e-5)


def test_single_training_image_still_fits():
    det = pc.PatchcoreCnnDetector().fit(_normals(1))
    assert det.anomaly_map(_normals(1, seed=3)[0]).shape == (48, 64)


def test_missing_pretrained_weights_point_to_the_setup_script(monkeypatch, tmp_path):
    monkeypatch.setenv("KIZUKI_CNN_WEIGHTS", "pretrained")
    monkeypatch.setattr(pc, "weights_path", lambda: tmp_path / "missing.pth")
    pc._extractor.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="setup_python.sh"):
            pc.PatchcoreCnnDetector().fit(_normals(2))
    finally:
        pc._extractor.cache_clear()


def test_device_can_be_forced(monkeypatch):
    monkeypatch.setenv("KIZUKI_TORCH_DEVICE", "cpu")
    assert pc.device().type == "cpu"


def test_batch_maps_match_one_image_at_a_time():
    det = pc.PatchcoreCnnDetector().fit(_normals(4))
    tests = _normals(5, seed=11)
    tests[2, 10:20, 10:20] = [0.9, 0.9, 0.1]
    batch = det.anomaly_maps(tests)
    assert len(batch) == 5
    assert det.anomaly_maps(tests[:0]) == []
    for img, m in zip(tests, batch):
        np.testing.assert_allclose(m, det.anomaly_map(img), atol=1e-5)


def test_reference_distances_skip_the_patches_own_image():
    # Two identical images: every patch has a zero-distance twin in the *other* image,
    # so the reference median is 0; a third, different image must not change that rule.
    imgs = _normals(2, seed=1)
    imgs[1] = imgs[0]
    det = pc.PatchcoreCnnDetector({"ref_samples": 10_000, "coreset_ratio": 1.0}).fit(imgs)
    assert det.scale_.offset == pytest.approx(0.0, abs=1e-3)


def test_greedy_coreset_picks_farthest_points_first():
    pts = torch.tensor([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [5.0, 0.0], [0.0, 7.0]])
    sel = pc.greedy_coreset(pts, 3, first=0).tolist()
    assert sel == [0, 2, 4]  # start, farthest from it, farthest from both


def test_greedy_coreset_covers_rare_patches():
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.05, (2000, 8))
    rare = rng.normal(0, 0.05, (5, 8)) + 3.0
    pts = torch.tensor(np.concatenate([common, rare]), dtype=torch.float32)
    sel = pc.greedy_coreset(pts, 20, first=0).numpy()
    assert (sel >= 2000).any()  # a random 1 % sample would usually miss them


def test_coreset_size_follows_ratio_and_cap():
    # 48 x 64 images -> CNN input 192 x 256 -> 24 x 32 patches per image
    det = pc.PatchcoreCnnDetector({"coreset_ratio": 0.1, "coreset_max": 50}).fit(_normals(4))
    assert len(det.bank_) == 50
    det = pc.PatchcoreCnnDetector({"coreset_ratio": 0.1, "coreset_max": 100000}).fit(_normals(4))
    assert len(det.bank_) == int(round(4 * 24 * 32 * 0.1))
    det = pc.PatchcoreCnnDetector({"coreset_ratio": 1.0}).fit(_normals(4))
    assert len(det.bank_) == 4 * 24 * 32


def test_held_out_banks_never_contain_the_held_out_images(monkeypatch):
    imgs = _normals(4)
    seen = []
    real = pc.PatchcoreCnnDetector._maps_from_features

    def spy(self, grids, shape):
        seen.append(set(self.owner_.tolist()))
        return real(self, grids, shape)

    monkeypatch.setattr(pc.PatchcoreCnnDetector, "_maps_from_features", spy)
    folds = np.array_split(np.arange(4), 4)
    pc.PatchcoreCnnDetector({"coreset_ratio": 0.2})._held_out_maps(imgs, folds)
    assert [s.isdisjoint(set(f.tolist())) for s, f in zip(seen, folds)] == [True] * 4
    assert all(seen)


def test_pretrained_weights_are_loaded_from_the_cache(monkeypatch, tmp_path):
    from torchvision.models import resnet18
    torch.manual_seed(1)
    path = tmp_path / pc.WEIGHTS_FILE
    torch.save(resnet18().state_dict(), path)
    monkeypatch.setenv("KIZUKI_CNN_WEIGHTS", "pretrained")
    monkeypatch.setattr(pc, "weights_path", lambda: path)
    pc._extractor.cache_clear()
    try:
        model = pc._extractor(True, "cpu")
        expected = torch.load(path, weights_only=True)["conv1.weight"]
        assert torch.equal(model.conv1.weight, expected)
        assert pc.PatchcoreCnnDetector().fit(_normals(2)).anomaly_map(_normals(1)[0]).shape == (48, 64)
    finally:
        pc._extractor.cache_clear()


# --- sharpening: suppress the tails a CNN's receptive field spreads around a defect ----

def test_sharpen_keeps_a_flat_map_and_peaks():
    d = torch.full((1, 1, 6, 8), 2.0)
    np.testing.assert_allclose(pc.sharpen(d, 1, 1.0).numpy(), d.numpy())
    d[0, 0, 3, 4] = 10.0
    out = pc.sharpen(d, 1, 1.0)[0, 0]
    assert out[3, 4] == pytest.approx(10.0)  # the peak itself is unchanged
    assert out[3, 5] == pytest.approx(2.0 * 2.0 / 10.0)  # neighbour scaled by its ratio to the peak
    assert out[0, 0] == pytest.approx(2.0)  # out of the peak's reach


def test_sharpen_radius_zero_is_off():
    d = torch.rand((2, 1, 5, 5))
    assert torch.equal(pc.sharpen(d, 0, 1.0), d)


def test_sharpening_shrinks_the_detected_region_around_a_defect():
    from methods.base import defect_mask
    imgs = _normals(8, 64, 64)
    test = _normals(1, 64, 64, seed=21)[0]
    test[28:34, 28:34] = [0.95, 0.1, 0.1]
    truth = np.zeros((64, 64), bool)
    truth[28:34, 28:34] = True
    areas = {}
    for r in (0, 1):
        det = pc.PatchcoreCnnDetector({"sharpen_radius": r}).fit_calibrate(imgs, min_area=4)
        region = defect_mask(det.anomaly_map(test) >= det.auto_threshold_, 4)
        assert region[31, 31], r  # the defect is still found
        areas[r] = region.sum()
    assert areas[1] < areas[0]


def test_nearest_normal_finds_the_same_place_in_the_training_image():
    rng = np.random.default_rng(3)
    train = rng.random((4, 32, 32, 3))
    det = pc.PatchcoreCnnDetector({"refine": False, "coreset_ratio": 1.0}).fit(train)
    amap = np.zeros((32, 32))
    amap[20, 9] = 1.0
    near = det.nearest_normal(train[2:3], [amap])[0]
    # A training image is its own nearest: same image, same place, the 3x3 cells a feature averages.
    assert near["index"] == 2 and near["box"] == near["at"]
    x, y, w, h = near["at"]
    assert x <= 9 < x + w and y <= 20 < y + h and w == h == 3
    assert det.nearest_normal(train[:1], [np.zeros((32, 32))]) == [None]


def test_nearest_normal_goes_through_the_coreset():
    train = np.random.default_rng(4).random((4, 32, 32, 3))
    det = pc.PatchcoreCnnDetector({"refine": False, "coreset_ratio": 0.05}).fit(train)
    amap = np.zeros((32, 32))
    amap[0, 31] = 1.0
    near = det.nearest_normal(train[:2], [amap, amap])
    for n in near:
        x, y, w, h = n["box"]
        assert 0 <= n["index"] < 4 and 0 <= x and 0 <= y and x + w <= 32 and y + h <= 32
        assert n["at"][0] + n["at"][2] == 32 and n["at"][1] == 0
