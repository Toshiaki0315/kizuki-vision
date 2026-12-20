"""TDD tests for the single-method CLI (methods/run_method.py)."""
from __future__ import annotations

import json
import sys

import numpy as np

from methods import run_method


def _run(monkeypatch, capsys, *argv: str):
    monkeypatch.setattr(sys, "argv", ["run_method", *argv])
    code = run_method.main()
    return code, capsys.readouterr().out


def test_load_image_returns_scaled_rgb(image_dirs):
    train_dir, _ = image_dirs
    img = run_method.load_image(str(train_dir / "ok_00.png"), size=16)
    assert img.shape == (16, 16, 3)
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_list_prints_all_metadata(monkeypatch, capsys):
    code, out = _run(monkeypatch, capsys, "--list")
    assert code == 0
    assert len(json.loads(out)) == 12


def test_unknown_method_returns_error(monkeypatch, capsys):
    code, out = _run(monkeypatch, capsys, "--method", "nope")
    assert code == 1
    assert "Unknown method" in json.loads(out)["error"]


def test_missing_train_images_returns_error(monkeypatch, capsys, tmp_path, image_dirs):
    _, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--method", "pixel_zscore",
        "--train-dir", str(tmp_path / "empty"), "--test-image", str(test_dir / "ng_00.png"),
    )
    assert code == 1
    assert "No training images" in json.loads(out)["error"]


def test_run_uses_auto_threshold_when_not_given(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--method", "pixel_zscore",
        "--train-dir", str(train_dir), "--test-image", str(test_dir / "ng_00.png"),
    )
    assert code == 0
    res = json.loads(out)
    assert res["label"] == "NG"
    assert res["applied_threshold"] != 0.5


def test_run_manual_threshold_overrides(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--method", "pixel_zscore", "--threshold", "0.99",
        "--train-dir", str(train_dir), "--test-image", str(test_dir / "ok_00.png"),
    )
    assert code == 0
    res = json.loads(out)
    assert np.isclose(res["applied_threshold"], 0.99)


def test_run_reports_calibration(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    for strategy in ("loo", "in_sample"):
        code, out = _run(
            monkeypatch, capsys, "--method", "pixel_zscore", "--calibration", strategy,
            "--train-dir", str(train_dir), "--test-image", str(test_dir / "ok_00.png"),
        )
        assert code == 0
        assert json.loads(out)["calibration"]["strategy"] == strategy


def test_load_image_accepts_width_height(image_dirs):
    train_dir, _ = image_dirs
    img = run_method.load_image(str(train_dir / "ok_00.png"), size=(20, 12))
    assert img.shape == (12, 20, 3)
    assert run_method.load_folder(str(train_dir), size=(20, 12))[0][1].shape == (12, 20, 3)
