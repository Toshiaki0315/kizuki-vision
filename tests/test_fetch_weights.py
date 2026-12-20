"""Tests for tools/fetch_weights.py (download of the pretrained CNN weights; no network here)."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from methods import patchcore_cnn as pc  # noqa: E402
from tools import fetch_weights as fw  # noqa: E402


def test_downloads_into_the_torch_cache_once(monkeypatch, tmp_path):
    target = tmp_path / "hub" / "checkpoints" / pc.WEIGHTS_FILE
    monkeypatch.setattr(pc, "weights_path", lambda: target)
    calls = []

    def fake_download(url, dst, hash_prefix=None, progress=True):
        calls.append((url, hash_prefix))
        open(dst, "wb").write(b"weights")

    monkeypatch.setattr(fw, "download_url_to_file", fake_download)
    assert fw.fetch() == target and target.read_bytes() == b"weights"
    assert calls == [(pc.WEIGHTS_URL, "f37072fd")]
    fw.fetch()
    assert len(calls) == 1  # already there: nothing downloaded


def test_main_reports_the_path(monkeypatch, tmp_path, capsys):
    target = tmp_path / pc.WEIGHTS_FILE
    target.write_bytes(b"x")
    monkeypatch.setattr(pc, "weights_path", lambda: target)
    assert fw.main() == 0
    assert str(target) in capsys.readouterr().out


def test_main_explains_a_failed_download(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pc, "weights_path", lambda: tmp_path / "w.pth")

    def offline(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(fw, "download_url_to_file", offline)
    assert fw.main() == 1
    assert "no network" in capsys.readouterr().err
