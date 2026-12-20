"""TDD tests for the harder synthetic sample generator (tools/make_samples.py)."""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from methods.compare import expected_label
from tools import make_samples as ms

DATASET_DEFECTS = {
    "PCB-Trace": ["bridge", "missing_pad", "particle"],
    "Metal-Scratch": ["scratch", "dent", "stain"],
    "Fabric-Weave": ["broken_thread", "hole", "stain"],
}
CASES = [(d, f) for d, fs in DATASET_DEFECTS.items() for f in fs]


def test_dataset_catalog():
    assert {name: list(spec.defects) for name, spec in ms.DATASETS.items()} == DATASET_DEFECTS


@pytest.mark.parametrize("dataset", list(DATASET_DEFECTS))
def test_render_normal_is_uint8_rgb_with_empty_mask(dataset):
    img, mask = ms.render_sample(dataset, seed=1)
    assert img.shape == (ms.SIZE, ms.SIZE, 3) and img.dtype == np.uint8
    assert mask.shape == (ms.SIZE, ms.SIZE) and mask.dtype == bool
    assert not mask.any()


@pytest.mark.parametrize("dataset", list(DATASET_DEFECTS))
def test_render_is_deterministic_and_normals_vary(dataset):
    a, _ = ms.render_sample(dataset, seed=3)
    b, _ = ms.render_sample(dataset, seed=3)
    c, _ = ms.render_sample(dataset, seed=4)
    np.testing.assert_array_equal(a, b)
    assert np.abs(a.astype(int) - c.astype(int)).mean() > 0.5


@pytest.mark.parametrize("dataset,defect", CASES)
def test_defect_changes_image_only_inside_mask(dataset, defect):
    clean, _ = ms.render_sample(dataset, seed=7)
    bad, mask = ms.render_sample(dataset, seed=7, defect=defect)
    assert mask.sum() >= 20, "defect must be at least the default min_defect_area"
    assert mask.sum() <= 0.1 * mask.size
    np.testing.assert_array_equal(bad[~mask], clean[~mask])
    assert (bad[mask] != clean[mask]).any()


@pytest.mark.parametrize("dataset,defect", CASES)
def test_defect_position_is_random(dataset, defect):
    centers = set()
    for seed in range(4):
        _, mask = ms.render_sample(dataset, seed=seed, defect=defect)
        ys, xs = np.where(mask)
        centers.add((int(ys.mean()), int(xs.mean())))
    assert len(centers) >= 2


@pytest.mark.parametrize("dataset,defect", [("Metal-Scratch", "scratch"), ("Metal-Scratch", "stain"), ("Fabric-Weave", "stain")])
def test_low_contrast_defects_are_subtle(dataset, defect):
    clean, _ = ms.render_sample(dataset, seed=11)
    bad, mask = ms.render_sample(dataset, seed=11, defect=defect)
    delta = np.abs(bad.astype(float) - clean.astype(float))[mask].mean() / 255
    assert 0.01 < delta < 0.12


@pytest.mark.parametrize("defect", ["bridge", "missing_pad"])
def test_pcb_structural_defects_reuse_normal_colors(defect):
    """Bridge / missing pad use copper / board colors, so global color stats cannot see them."""
    clean, _ = ms.render_sample("PCB-Trace", seed=5)
    bad, mask = ms.render_sample("PCB-Trace", seed=5, defect=defect)
    normal_colors = clean.reshape(-1, 3).astype(float)
    lo, hi = normal_colors.min(axis=0) - 8, normal_colors.max(axis=0) + 8
    defect_colors = bad[mask].astype(float)
    assert ((defect_colors >= lo) & (defect_colors <= hi)).all()


def test_unknown_dataset_or_defect_raises():
    with pytest.raises(ValueError, match="dataset"):
        ms.render_sample("Nope", seed=0)
    with pytest.raises(ValueError, match="defect"):
        ms.render_sample("PCB-Trace", seed=0, defect="scratch")


def test_generate_dataset_layout():
    data = ms.generate_dataset("Metal-Scratch", seed=0, n_train=5, n_test_ok=2, n_per_defect=1)
    assert [n for n, _ in data["train"]] == [f"ok_{i:02d}.png" for i in range(5)]
    test_names = [n for n, _ in data["test"]]
    assert test_names == ["ok_00.png", "ok_01.png", "ng_scratch_00.png", "ng_dent_00.png", "ng_stain_00.png"]
    assert [expected_label(n) for n in test_names] == ["OK", "OK", "NG", "NG", "NG"]
    assert [n for n, _ in data["masks"]] == test_names[2:]
    train_imgs = np.stack([im for _, im in data["train"]])
    test_imgs = np.stack([im for _, im in data["test"]])
    assert not any((test_imgs[i] == t).all() for i in range(2) for t in train_imgs), "test OK must not repeat train"


def test_write_dataset_and_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["make_samples", "--out", str(tmp_path), "--datasets", "Fabric-Weave", "--n-train", "3",
         "--n-test-ok", "1", "--n-per-defect", "1"],
    )
    assert ms.main() == 0
    root = tmp_path / "織物"
    assert sorted(p.name for p in (root / "train").iterdir()) == ["ok_00.png", "ok_01.png", "ok_02.png"]
    assert sorted(p.name for p in (root / "test").iterdir()) == [
        "ng_broken_thread_00.png", "ng_hole_00.png", "ng_stain_00.png", "ok_00.png",
    ]
    mask = np.asarray(Image.open(root / "ground_truth" / "ng_hole_00.png"))
    assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 255} and (mask == 255).sum() >= 20
    img = np.asarray(Image.open(root / "test" / "ok_00.png"))
    assert img.shape == (ms.SIZE, ms.SIZE, 3)


def test_cli_rejects_unknown_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["make_samples", "--out", str(tmp_path), "--datasets", "Nope"])
    assert ms.main() == 1
    assert "Unknown dataset" in capsys.readouterr().out


def test_folder_names_are_japanese_and_cover_every_dataset():
    assert set(ms.FOLDER_NAMES) == set(ms.DATASETS)
    names = list(ms.FOLDER_NAMES.values())
    assert len(set(names)) == len(names)
    for name in names:
        assert unicodedata.normalize("NFC", name) == name  # same bytes on every OS / git
        assert not name.isascii()


def test_checked_in_samples_use_the_generator_folder_names():
    samples = Path(__file__).resolve().parents[1] / "samples"
    for name in ms.FOLDER_NAMES.values():
        assert (samples / name / "train").is_dir() and (samples / name / "test").is_dir(), name
