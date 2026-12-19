"""TDD tests for the JSON-lines engine server used by the Tauri GUI (methods/gui_server.py)."""
from __future__ import annotations

import base64
import io
import json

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


def _call(state, **req):
    return gs.handle({"id": 1, **req}, state)


def test_registry_does_not_treat_gui_server_as_method():
    assert len(discover_methods()) == 12


def test_ping():
    res = _call(gs.EngineState(), cmd="ping")
    assert res == {"id": 1, "ok": True, "result": {"engine": "kizuki-vision", "methods": 12}}


def test_unknown_command_and_bad_request_are_errors():
    res = _call(gs.EngineState(), cmd="nope")
    assert res["ok"] is False and "Unknown command" in res["error"]
    assert gs.handle({"id": 7}, gs.EngineState())["ok"] is False


def test_list_methods_returns_bilingual_metadata():
    res = _call(gs.EngineState(), cmd="list_methods")["result"]
    assert len(res) == 12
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
    assert len(res["calibration_maps"]) == 4 and len(res["calibration_maps"][0]) == 32 * 32
    assert 0.05 <= res["auto_threshold"] <= 0.99
    assert res["cached"] is False
    again = _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert again["cached"] is True and again["auto_threshold"] == res["auto_threshold"]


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
    assert len(ng["anomaly_map"]) == 32 * 32
    assert all(0.0 <= v <= 1.0 for v in ng["anomaly_map"])
    assert max(ng["anomaly_map"]) > 0.9
    png = Image.open(io.BytesIO(base64.b64decode(ng["input_png"])))
    assert png.size == (32, 32) and png.mode == "RGB"
    assert len(ng["gt_mask"]) == 32 * 32 and sum(ng["gt_mask"]) == 16 * 16
    assert res["images"][1]["gt_mask"] is None
    assert ng["inference_ms"] >= 0
    assert res["fit"]["auto_threshold"] == pytest.approx(
        _call(state, cmd="fit", method="pixel_zscore", dataset=str(dataset), size=32)["result"]["auto_threshold"]
    )


def test_map_values_are_rounded_for_transport(dataset):
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)
    values = res["result"]["images"][0]["anomaly_map"]
    assert all(round(v, 4) == v for v in values)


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
    assert len(res["images"][0]["anomaly_map"]) == 256


def test_analyze_reports_source_aspect_ratio(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "wide"
    for sub, names in (("train", ["ok_0.png", "ok_1.png", "ok_2.png"]), ("test", ["ok_9.png"])):
        (root / sub).mkdir(parents=True)
        for n in names:
            Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(root / sub / n)
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(root), size=16)["result"]
    assert res["aspect"] == pytest.approx(32 / 24)
    assert len(res["images"][0]["anomaly_map"]) == 16 * 16


def test_square_dataset_has_aspect_one(dataset):
    res = _call(gs.EngineState(), cmd="analyze_all", method="pixel_zscore", dataset=str(dataset), size=32)["result"]
    assert res["aspect"] == 1.0
