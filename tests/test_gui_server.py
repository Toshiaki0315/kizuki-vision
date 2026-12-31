"""TDD tests for the JSON-lines engine server used by the Tauri GUI (methods/gui_server.py)."""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from methods import gui_server as gs
from methods.registry import discover_methods


@pytest.fixture
def dataset(image_dirs):
    train_dir, test_dir = image_dirs
    root = train_dir.parent
    gt_dir = root / "ground_truth"
    gt_dir.mkdir()
    gt = np.zeros((32, 32), np.uint8)
    gt[8:24, 8:24] = 255
    Image.fromarray(gt).save(gt_dir / "ng_00.png")
    return root


def _map(encoded):
    """Decode a transported anomaly map (base64 little-endian uint16, 0..65535 -> 0..1)."""
    return np.frombuffer(base64.b64decode(encoded), dtype="<u2") / 65535.0


def _mask(encoded):
    return np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)


def _call(state, **req):
    return gs.handle({"id": 1, **req}, state)


def test_registry_does_not_treat_gui_server_as_method():
    assert len(discover_methods()) == 14


def test_ping():
    res = _call(gs.EngineState(), cmd="ping")
    assert res == {"id": 1, "ok": True, "result": {"engine": "kizuki-vision", "methods": 14}}


def test_unknown_command_and_bad_request_are_errors():
    res = _call(gs.EngineState(), cmd="nope")
    assert res["ok"] is False and "Unknown command" in res["error"]
    assert gs.handle({"id": 7}, gs.EngineState())["ok"] is False


def test_list_methods_returns_bilingual_metadata():
    res = _call(gs.EngineState(), cmd="list_methods")["result"]
    assert len(res) == 14
    assert {"ja", "en"} <= set(res[0]["name"]) and "pros" in res[0]


def test_list_datasets(dataset, tmp_path):
    import shutil
    root = tmp_path / "datasets"
    for sub in ("train", "test", "ground_truth"):
        shutil.copytree(dataset / sub, root / "Board" / sub)
    (root / "not_a_dataset").mkdir()
    res = _call(gs.EngineState(), cmd="list_datasets", root=str(root))["result"]
    assert [d["name"] for d in res] == ["Board"]
    d = res[0]
    assert d["path"] == str(root / "Board")
    assert d["train_count"] == 4
    assert d["has_ground_truth"] is True
    assert d["test"] == [
        {"name": "ng_00.png", "expected": "NG"},
        {"name": "ok_00.png", "expected": "OK"},
        {"name": "unlabeled.png", "expected": None},
    ]


def test_list_datasets_missing_root_is_error(tmp_path):
    res = _call(gs.EngineState(), cmd="list_datasets", root=str(tmp_path / "missing"))
    assert res["ok"] is False


def test_fit_returns_calibration_maps_and_caches(dataset):
    state = gs.EngineState()
    res = _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert (res["width"], res["height"]) == (32, 32)
    assert res["calibration"]["strategy"] == "loo"
    assert len(res["calibration_maps"]) == 4 and _map(res["calibration_maps"][0]).size == 32 * 32
    assert 0.05 <= res["auto_threshold"] <= 0.99
    assert res["cached"] is False
    again = _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert again["cached"] is True and again["auto_threshold"] == res["auto_threshold"]


def test_keeps_the_most_recently_used_fits_only(dataset, monkeypatch):
    monkeypatch.setattr(gs, "MAX_DETECTORS", 2)
    state = gs.EngineState()
    fit = lambda size: _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=size)["result"]
    fit(16)
    fit(24)
    assert fit(16)["cached"] is True  # used again: now the most recent
    fit(32)  # one too many: the fit at 24 goes, the one at 16 stays
    assert sorted(k[2] for k in state.detectors) == [16, 32]
    assert sorted(k[2] for k in state.fit_ms) == [16, 32]
    assert fit(16)["cached"] is True
    assert fit(24)["cached"] is False


def test_scores_test_images_a_few_at_a_time(dataset, monkeypatch):
    state = gs.EngineState()
    whole = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]  # one call
    monkeypatch.setattr(gs, "INFER_CHUNK", 2)
    det = next(iter(state.detectors.values()))
    calls = []
    original = type(det).anomaly_maps
    monkeypatch.setattr(type(det), "anomaly_maps", lambda self, images: calls.append(len(images)) or original(self, images))
    res = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert calls == [2, 1]  # 3 test images, at most 2 per call
    # Same maps, in the same order, as before.
    assert [r["image"] for r in res["images"]] == [r["image"] for r in whole["images"]]
    assert [r["anomaly_map"] for r in res["images"]] == [r["anomaly_map"] for r in whole["images"]]


def test_fit_rejects_unknown_method_and_bad_dataset(dataset, tmp_path):
    state = gs.EngineState()
    assert _call(state, cmd="fit", method="nope", dataset=str(dataset))["ok"] is False
    assert "Unknown method" in _call(state, cmd="fit", method="nope", dataset=str(dataset))["error"]
    res = _call(state, cmd="fit", method="pixel_zscore", dataset=str(tmp_path / "missing"))
    assert res["ok"] is False and "dataset" in res["error"].lower()


def test_analyze_all_returns_maps_images_and_ground_truth(dataset):
    state = gs.EngineState()
    res = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert [r["image"] for r in res["images"]] == ["ng_00.png", "ok_00.png", "unlabeled.png"]
    ng = res["images"][0]
    assert ng["expected"] == "NG"
    amap = _map(ng["anomaly_map"])
    assert amap.size == 32 * 32
    assert amap.min() >= 0.0 and amap.max() <= 1.0
    assert amap.max() > 0.9
    png = Image.open(io.BytesIO(base64.b64decode(ng["input_png"])))
    assert png.size == (32, 32) and png.mode == "RGB"
    gt = _mask(ng["gt_mask"])
    assert gt.size == 32 * 32 and gt.sum() == 16 * 16
    assert res["images"][1]["gt_mask"] is None
    assert ng["inference_ms"] >= 0
    assert res["fit"]["auto_threshold"] == pytest.approx(
        _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]["auto_threshold"]
    )


def test_analysis_sends_the_focus_regions_narrow_to(dataset, monkeypatch):
    from methods.pixel_zscore import PixelZscoreDetector
    state = gs.EngineState()
    res = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert res["fit"]["refine"] is None
    assert all(im["focus_mask"] is None for im in res["images"])

    focus = np.zeros((32, 32), dtype=bool)
    focus[8:16, 8:24] = True
    monkeypatch.setattr(PixelZscoreDetector, "focus_masks", lambda self, images, maps: [focus] * len(images))
    monkeypatch.setattr(PixelZscoreDetector, "refine_", {"method": "pca_patch", "scores": {"none": 0.1, "pca_patch": 0.8}}, raising=False)
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert res["fit"]["refine"] == {"method": "pca_patch", "scores": {"none": 0.1, "pca_patch": 0.8}}
    sent = _mask(res["images"][0]["focus_mask"])
    assert sent.size == 32 * 32 and sent.sum() == 8 * 16


def test_maps_are_sent_as_compact_uint16(dataset):
    state = gs.EngineState()
    res = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert res["encoding"] == {"map": "u16le-base64", "mask": "u8-base64"}
    det = next(iter(state.detectors.values()))
    img = np.asarray(Image.open(dataset / "test" / "ng_00.png").convert("RGB").resize((32, 32)), dtype=float) / 255
    expected = det.anomaly_map(img).ravel()
    np.testing.assert_allclose(_map(res["images"][0]["anomaly_map"]), expected, atol=1 / 65535)


def test_serve_processes_json_lines():
    stdin = io.StringIO('{"id": 1, "cmd": "ping"}\nnot json\n\n{"id": 2, "cmd": "nope"}\n')
    stdout = io.StringIO()
    gs.serve(stdin, stdout, gs.EngineState())
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [(r.get("id"), r["ok"]) for r in lines] == [(1, True), (None, False), (2, False)]
    assert "JSON" in lines[1]["error"]


def test_open_folder_accepts_a_dataset_folder(dataset):
    res = _call(gs.EngineState(), cmd="open_folder", path=str(dataset))["result"]
    assert [d["path"] for d in res] == [str(dataset)]
    assert res[0]["name"] == dataset.name and res[0]["train_count"] == 4


def test_open_folder_accepts_a_folder_of_datasets(dataset, tmp_path):
    import shutil
    root = tmp_path / "many"
    for name in ("B", "A"):
        for sub in ("train", "test"):
            shutil.copytree(dataset / sub, root / name / sub)
    res = _call(gs.EngineState(), cmd="open_folder", path=str(root))["result"]
    assert [d["name"] for d in res] == ["A", "B"]
    assert res[0]["has_ground_truth"] is False


def test_open_folder_rejects_other_folders(tmp_path):
    (tmp_path / "empty").mkdir()
    res = _call(gs.EngineState(), cmd="open_folder", path=str(tmp_path / "empty"))
    assert res["ok"] is False and "train/" in res["error"]
    assert _call(gs.EngineState(), cmd="open_folder", path=str(tmp_path / "missing"))["ok"] is False


def test_dataset_without_training_images_is_an_error(tmp_path):
    for sub in ("train", "test"):
        (tmp_path / "d" / sub).mkdir(parents=True)
    res = _call(gs.EngineState(), cmd="fit", method="pixel_zscore", dataset=str(tmp_path / "d"))
    assert res["ok"] is False and "No training images" in res["error"]


def test_analyze_keeps_dataset_aspect_ratio_option(dataset):
    """Datasets of any image size are resized to the requested square size."""
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=16)["result"]
    assert (res["fit"]["width"], res["fit"]["height"]) == (16, 16)
    assert _map(res["images"][0]["anomaly_map"]).size == 256


def test_analyze_reports_source_aspect_ratio(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "wide"
    for sub, names in (("train", ["ok_0.png", "ok_1.png", "ok_2.png"]), ("test", ["ok_9.png"])):
        (root / sub).mkdir(parents=True)
        for n in names:
            Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(root / sub / n)
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(root), size=16)["result"]
    assert res["aspect"] == pytest.approx(32 / 24)
    # The long side gets `size` pixels and the aspect ratio is kept: 16 x 12.
    assert (res["fit"]["width"], res["fit"]["height"]) == (16, 12)
    assert _map(res["images"][0]["anomaly_map"]).size == 16 * 12
    assert all(_map(m).size == 16 * 12 for m in res["fit"]["calibration_maps"])
    png = Image.open(io.BytesIO(base64.b64decode(res["images"][0]["input_png"])))
    assert png.size == (16, 12)


def test_square_dataset_has_aspect_one(dataset):
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert res["aspect"] == 1.0


@pytest.mark.parametrize("aspect,size,shape", [
    (1.0, 64, (64, 64)),
    (320 / 240, 128, (128, 96)),
    (240 / 320, 128, (96, 128)),
    (10.0, 64, (64, 8)),  # the short side never goes below 8 px
])
def test_analysis_shape_keeps_aspect_with_long_side_size(aspect, size, shape):
    assert gs.analysis_shape(aspect, size) == shape


@pytest.mark.parametrize("size", [4, 1024, "big"])
def test_unsupported_size_is_rejected(dataset, size):
    res = _call(gs.EngineState(), cmd="fit", method="pixel_zscore", dataset=str(dataset), size=size)
    assert res["ok"] is False and "size" in res["error"].lower()


def test_wide_ground_truth_masks_follow_the_analysis_shape(tmp_path):
    rng = np.random.default_rng(1)
    root = tmp_path / "wide"
    for sub, names in (("train", ["ok_0.png", "ok_1.png", "ok_2.png"]), ("test", ["ng_0.png"])):
        (root / sub).mkdir(parents=True)
        for n in names:
            Image.fromarray(rng.integers(100, 120, (24, 32, 3), dtype=np.uint8)).save(root / sub / n)
    (root / "ground_truth").mkdir()
    gt = np.zeros((24, 32), np.uint8)
    gt[:, :16] = 255
    Image.fromarray(gt).save(root / "ground_truth" / "ng_0.png")
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(root), size=16)["result"]
    mask = _mask(res["images"][0]["gt_mask"]).reshape(12, 16)
    assert mask[:, :8].all() and not mask[:, 8:].any()


def _count_loads(monkeypatch):
    calls = []
    real = gs.load_folder

    def counting(folder, size=64):
        calls.append(Path(folder).name)
        return real(folder, size)

    monkeypatch.setattr(gs, "load_folder", counting)
    return calls


def test_images_are_loaded_once_per_dataset_and_size(dataset, monkeypatch):
    calls = _count_loads(monkeypatch)
    state = gs.EngineState()
    for method in ("pixel_zscore", "padim_lite", "ssim_diff"):
        assert _call(state, cmd="analyze_all", method=method, dataset=str(dataset), size=32)["ok"]
    assert sorted(calls) == ["test", "train"]
    _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=16)
    assert sorted(calls) == ["test", "test", "train", "train"]


def test_changed_files_are_reloaded_and_refitted(dataset, monkeypatch):
    calls = _count_loads(monkeypatch)
    state = gs.EngineState()
    first = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(dataset / "test" / "ok_00.png")
    second = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert sorted(calls) == ["test", "test", "train", "train"]
    assert second["fit"]["cached"] is False
    ok_first = next(i for i in first["images"] if i["image"] == "ok_00.png")
    ok_second = next(i for i in second["images"] if i["image"] == "ok_00.png")
    assert ok_first["input_png"] != ok_second["input_png"]


def test_only_a_few_datasets_stay_loaded(dataset, monkeypatch):
    state = gs.EngineState()
    for size in (16, 24, 32, 40):
        _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=size)
    assert len(state.images) == gs.MAX_LOADED_DATASETS


def test_analysis_reports_pixel_auroc_like_compare(dataset):
    from methods import compare
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    train = np.stack([im for _, im in compare.load_folder(str(dataset / "train"), 32)])
    tests = compare.load_folder(str(dataset / "test"), 32)
    masks = compare.load_masks(str(dataset / "ground_truth"), 32)
    expected = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks)["methods"][0]
    assert res["pixel_auroc"] is not None
    assert res["pixel_auroc"] == expected["pixel_auroc"]


def test_pixel_auroc_is_null_without_ground_truth(image_dirs):
    root = image_dirs[0].parent
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(root), size=32)["result"]
    assert res["pixel_auroc"] is None


def test_analyze_all_maps_every_image_in_one_batch(dataset, monkeypatch):
    from methods.pixel_zscore import PixelZscoreDetector
    calls = []
    real = PixelZscoreDetector.anomaly_maps

    def batched(self, images):
        calls.append(len(images))
        return real(self, images)

    monkeypatch.setattr(PixelZscoreDetector, "anomaly_maps", batched)
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)
    assert res["ok"], res
    assert calls == [3]
    times = {r["inference_ms"] for r in res["result"]["images"]}
    assert len(times) == 1  # per-image share of the batch time


@pytest.fixture
def screws(tmp_path):
    """Screws at random angles; the defective one has a red spot on the shank."""
    from test_preprocess import _screw
    root = tmp_path / "screws"
    for sub in ("train", "test", "ground_truth"):
        (root / sub).mkdir(parents=True)

    def save(path, img):
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)

    for i, angle in enumerate([0, 50, 100, 150, 200, 250]):
        save(root / "train" / f"ok_{i:02d}.png", _screw(angle, 4, -3)[0])
    save(root / "test" / "ok_00.png", _screw(300)[0])
    img, mask = _screw(70, -5, 5, marker=True)
    save(root / "test" / "ng_00.png", img)
    Image.fromarray(mask.astype(np.uint8) * 255).save(root / "ground_truth" / "ng_00.png")
    return root


def test_preprocessing_defaults_to_none(screws):
    state = gs.EngineState()
    plain = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(screws), size=128)["result"]
    none = _call(state, cmd="analyze_all", method="pixel_zscore", dataset=str(screws), size=128, preprocess="none")["result"]
    strip = lambda res: [{k: v for k, v in r.items() if k != "inference_ms"} for r in res["images"]]  # noqa: E731
    assert strip(plain) == strip(none)
    assert none["fit"]["cached"] is True


def test_alignment_moves_images_and_masks_and_helps_pixel_methods(screws):
    state = gs.EngineState()
    req = dict(cmd="analyze_all", method="pixel_zscore", dataset=str(screws), size=128)
    plain = _call(state, **req)["result"]
    aligned = _call(state, **req, preprocess="align")["result"]
    assert aligned["fit"]["cached"] is False  # its own fit
    by = lambda res, name: next(r for r in res["images"] if r["image"] == name)  # noqa: E731
    assert by(aligned, "ng_00.png")["input_png"] != by(plain, "ng_00.png")["input_png"]
    gt_plain, gt_aligned = _mask(by(plain, "ng_00.png")["gt_mask"]), _mask(by(aligned, "ng_00.png")["gt_mask"])
    assert not np.array_equal(gt_plain, gt_aligned)
    assert int(gt_aligned.sum()) == pytest.approx(int(gt_plain.sum()), rel=0.3)
    # Normal screw: far fewer hot pixels once every screw has the same pose.
    hot = lambda res: (_map(by(res, "ok_00.png")["anomaly_map"]) > 0.5).sum()  # noqa: E731
    assert hot(aligned) < hot(plain) / 2


def test_unknown_preprocessing_is_rejected(screws):
    res = _call(gs.EngineState(), cmd="fit", method="pixel_zscore", dataset=str(screws), size=64, preprocess="blur")
    assert res["ok"] is False and "preprocess" in res["error"].lower()


# --- training images, for checking the normal set ---------------------------

def test_train_images_come_in_the_order_of_the_calibration_maps(dataset):
    # A defective image slipped into the normal training set: its held-out map must
    # be the hottest one, and the image list must name it at the same index.
    bad = np.full((32, 32, 3), 0.5)
    bad[8:24, 8:24] = [0.95, 0.05, 0.05]
    Image.fromarray((bad * 255).astype(np.uint8)).save(dataset / "train" / "ok_02.png")
    state = gs.EngineState()
    fit = _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    res = _call(state, cmd="train_images", dataset=str(dataset), size=32)["result"]
    names = [r["image"] for r in res["images"]]
    assert names == ["ok_00.png", "ok_01.png", "ok_02.png", "ok_03.png"]
    hottest = int(np.argmax([_map(m).max() for m in fit["calibration_maps"]]))
    assert names[hottest] == "ok_02.png"
    png = Image.open(io.BytesIO(base64.b64decode(res["images"][2]["input_png"])))
    assert png.size == (32, 32)
    assert np.asarray(png)[16, 16].tolist() == [242, 12, 12]


def test_train_images_follow_size_and_preprocessing(screws):
    state = gs.EngineState()
    plain = _call(state, cmd="train_images", dataset=str(screws), size=128)["result"]["images"]
    aligned = _call(state, cmd="train_images", dataset=str(screws), size=128, preprocess="align")["result"]["images"]
    assert len(plain) == len(aligned) == 6
    assert plain[1]["input_png"] != aligned[1]["input_png"]
    assert Image.open(io.BytesIO(base64.b64decode(plain[0]["input_png"]))).size == (128, 96)


def test_train_images_reject_bad_requests(dataset, tmp_path):
    state = gs.EngineState()
    assert _call(state, cmd="train_images", dataset=str(tmp_path / "missing"))["ok"] is False
    assert _call(state, cmd="train_images", dataset=str(dataset), size=3)["ok"] is False
    assert _call(state, cmd="train_images", dataset=str(dataset), preprocess="blur")["ok"] is False


# --- leaving training images out ---------------------------------------------

def _with_bad_training_image(dataset):
    bad = np.full((32, 32, 3), 0.5)
    bad[8:24, 8:24] = [0.95, 0.05, 0.05]
    Image.fromarray((bad * 255).astype(np.uint8)).save(dataset / "train" / "ok_02.png")


def test_excluded_training_images_are_left_out_of_the_fit(dataset):
    _with_bad_training_image(dataset)
    state = gs.EngineState()
    base = dict(cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)
    full = _call(state, **base)["result"]["fit"]
    assert full["train_names"] == ["ok_00.png", "ok_01.png", "ok_02.png", "ok_03.png"]
    assert full["excluded"] == [] and full["excluded_maps"] == []

    out = _call(state, **base, exclude=["ok_02.png"])["result"]["fit"]
    assert out["train_names"] == ["ok_00.png", "ok_01.png", "ok_03.png"]
    assert len(out["calibration_maps"]) == 3
    assert out["cached"] is False
    assert out["auto_threshold"] < full["auto_threshold"]  # the bad image no longer pushes it up
    # The left-out image is scored by the model that did not see it.
    assert out["excluded"] == ["ok_02.png"]
    assert _map(out["excluded_maps"][0]).max() > 0.9

    # Each set of exclusions is its own cached fit; the full one is kept.
    assert _call(state, **base)["result"]["fit"]["cached"] is True
    assert _call(state, **base, exclude=["ok_02.png"])["result"]["fit"]["cached"] is True


def test_exclusions_are_normalised(dataset):
    state = gs.EngineState()
    base = dict(cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)
    a = _call(state, **base, exclude=["ok_03.png", "ok_01.png", "gone.png", "ok_01.png"])["result"]
    assert a["excluded"] == ["ok_01.png", "ok_03.png"]  # sorted, unknown names dropped
    b = _call(state, **base, exclude=["ok_01.png", "ok_03.png"])["result"]
    assert b["cached"] is True
    assert _call(state, **base, exclude=["gone.png"])["result"]["excluded"] == []


def test_exclusions_are_validated(dataset):
    state = gs.EngineState()
    base = dict(cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)
    assert _call(state, **base, exclude="ok_01.png")["ok"] is False
    assert _call(state, **base, exclude=[1])["ok"] is False
    every = _call(state, **base, exclude=["ok_00.png", "ok_01.png", "ok_02.png", "ok_03.png"])
    assert every["ok"] is False and "every" in every["error"]


def test_an_unexpected_failure_is_answered_not_fatal(dataset, monkeypatch, capsys):
    """Anything a command raises (PyTorch's RuntimeError, PIL's DecompressionBombError,
    MemoryError, ...) comes back as ``ok: false``; the engine keeps serving."""
    def boom(state, req):
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setitem(gs.COMMANDS, "fit", boom)
    stdin = io.StringIO('{"id": 1, "cmd": "fit"}\n{"id": 2, "cmd": "ping"}\n')
    stdout = io.StringIO()
    gs.serve(stdin, stdout, gs.EngineState())
    first, second = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert first["id"] == 1 and first["ok"] is False
    # Where it happened: the engine's own line in the message, the whole traceback in the log.
    assert re.fullmatch(r"RuntimeError: MPS backend out of memory \(gui_server\.py:\d+\)", first["error"])
    log = capsys.readouterr().err
    assert "Traceback" in log and "in boom" in log
    assert second["ok"] is True


def test_a_too_large_image_is_an_error(dataset, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # stands in for a > 179 megapixel image
    res = _call(gs.EngineState(), cmd="fit", method="pixel_zscore", dataset=dataset)
    assert res["ok"] is False and "DecompressionBombError" in res["error"]


def test_a_request_that_is_not_an_object_is_an_error():
    stdout = io.StringIO()
    gs.serve(io.StringIO('[1, 2]\n{"id": 3, "cmd": "ping"}\n'), stdout, gs.EngineState())
    first, second = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert first["id"] is None and first["ok"] is False and "object" in first["error"]
    assert second["ok"] is True


def test_hidden_files_are_not_images(dataset):
    for sub in ("train", "test", "ground_truth"):
        (dataset / sub / "._ok_00.png").write_bytes(b"\x00\x05\x16\x07")
    info = gs.describe_dataset(dataset)
    assert info["train_count"] == 4 and len(info["test"]) == 3
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset))
    assert res["ok"], res.get("error")


def test_mask_of_another_image_format_is_used(dataset):
    (dataset / "ground_truth" / "ng_99.png").write_bytes((dataset / "ground_truth" / "ng_00.png").read_bytes())
    ng = dataset / "test" / "ng_00.png"
    Image.open(ng).save(ng.with_suffix(".jpg"), quality=95)
    ng.unlink()
    assert gs.describe_dataset(dataset)["unmatched_masks"] == ["ng_99.png"]
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset))["result"]
    by_name = {i["image"]: i for i in res["images"]}
    assert by_name["ng_00.jpg"]["gt_mask"] is not None
    assert res["pixel_auroc"] is not None


def test_source_aspect_follows_the_exif_orientation(dataset):
    exif = Image.Exif()
    exif[0x0112] = 6
    for p in (dataset / "test").iterdir():
        p.unlink()
    Image.new("RGB", (40, 20)).save(dataset / "test" / "ok_a.jpg", exif=exif)
    assert gs._source_aspect(dataset) == 0.5


def test_analysis_names_the_normal_image_compared_with(dataset):
    state = gs.EngineState()
    req = dict(cmd="analyze_all", method="patchcore_lite", dataset=str(dataset), size=32, exclude=["ok_00.png"])
    res = _call(state, **req)["result"]
    assert res["compares"] == "nearest" and res["mean_png"] is None
    near = {i["image"]: i["nearest"] for i in res["images"]}["ng_00.png"]
    assert near["image"] in ("ok_01.png", "ok_02.png", "ok_03.png")  # never the one left out
    x, y, w, h = near["at"]
    assert 8 <= x and 8 <= y and x + w <= 24 and y + h <= 24  # inside the defect
    # Every image named comes along, as the engine sees it.
    named = {i["nearest"]["image"] for i in res["images"] if i["nearest"]}
    assert set(res["normal_png"]) == named
    train = {i["image"]: i["input_png"] for i in _call(state, cmd="train_images", dataset=str(dataset), size=32)["result"]["images"]}
    assert res["normal_png"][near["image"]] == train[near["image"]]


def test_methods_that_compare_by_position_send_the_mean_normal_image(dataset):
    state = gs.EngineState()
    req = dict(cmd="analyze_all", method="padim_lite", dataset=str(dataset), size=32, exclude=["ok_00.png"])
    res = _call(state, **req)["result"]
    assert res["compares"] == "position" and res["normal_png"] == {}
    assert all(i["nearest"] is None for i in res["images"])
    mean = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["mean_png"])))) / 255
    used = np.stack([img for name, img in gs.load_folder(str(dataset / "train"), 32) if name != "ok_00.png"])
    np.testing.assert_allclose(mean, used.mean(axis=0), atol=0.003)  # without the one left out


def test_colour_methods_send_no_mean_image(dataset):
    res = _call(gs.EngineState(), cmd="analyze_all", method="gmm_color", dataset=str(dataset), size=32)["result"]
    assert res["compares"] == "color" and res["mean_png"] is None


def test_every_method_says_what_it_compares_with():
    by = {}
    for mid, cls in discover_methods().items():
        by.setdefault(cls.COMPARES, set()).add(mid)
    assert by["nearest"] == {"patchcore_cnn", "patchcore_lite"}
    assert by["color"] == {"color_hist_diff", "mahalanobis_global", "gmm_color", "isolation_forest_patch"}
    assert set(by) == {"nearest", "color", "position"} and len(by["position"]) == 8
