"""Shared fixtures: tiny synthetic OK/NG image folders written as PNG."""
from __future__ import annotations

import os
from pathlib import Path

# CNN methods in tests: CPU (deterministic) and random weights (no download, no network).
os.environ.setdefault("KIZUKI_TORCH_DEVICE", "cpu")
os.environ.setdefault("KIZUKI_CNN_WEIGHTS", "random")

import numpy as np
import pytest
from PIL import Image


def _save(path: Path, arr: np.ndarray) -> None:
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


@pytest.fixture
def image_dirs(tmp_path: Path):
    rng = np.random.default_rng(0)
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    train_dir.mkdir()
    test_dir.mkdir()

    def normal() -> np.ndarray:
        return 0.5 + rng.normal(0, 0.02, (32, 32, 3))

    for i in range(4):
        _save(train_dir / f"ok_{i:02d}.png", normal())
    _save(test_dir / "ok_00.png", normal())
    ng = normal()
    ng[8:24, 8:24] = [0.95, 0.05, 0.05]
    _save(test_dir / "ng_00.png", ng)
    _save(test_dir / "unlabeled.png", normal())
    return train_dir, test_dir
