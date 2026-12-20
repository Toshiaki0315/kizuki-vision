"""TDD tests for the synthetic screw inspection dataset (tools/make_screws.py)."""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import binary_dilation

from methods.compare import expected_label
from tools import make_screws as mk

DEFECTS = ["burr", "damage", "rust", "plating", "wrong_type"]


def test_defect_catalog():
    assert list(mk.DEFECTS) == DEFECTS


def test_normal_is_320x240_rgb_with_empty_mask():
    img, mask = mk.render_sample(seed=3)
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    assert mask.shape == (240, 320) and mask.dtype == bool and not mask.any()


def test_rendering_is_deterministic():
    a, ma = mk.render_sample(seed=11, defect="rust")
    b, mb = mk.render_sample(seed=11, defect="rust")
    assert np.array_equal(a, b) and np.array_equal(ma, mb)


def test_normal_screws_vary_in_pose_like_the_reference_sheet():
    params = [mk.screw_params(s) for s in range(200)]
    poses = Counter(p.pose for p in params)
    assert set(poses) == {"side", "upright", "top"}
    assert all(n >= 20 for n in poses.values())
    sides = [p for p in params if p.pose == "side"]
    assert {p.head_right for p in sides} == {True, False}
    assert np.ptp([p.theta for p in sides]) > np.radians(40)


def test_normal_screws_differ_from_each_other():
    a, _ = mk.render_sample(seed=1)
    b, _ = mk.render_sample(seed=2)
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 3


def test_screw_is_visible_against_the_background():
    for seed in range(6):
        img, _ = mk.render_sample(seed=seed)
        obj = mk.object_mask(mk.screw_params(seed))
        assert 2_000 < obj.sum() < 0.5 * obj.size
        # A metal screw: highlights brighter and shadows darker than the gray background.
        lum = img.mean(axis=2)
        assert lum[obj].max() - np.median(lum[~obj]) > 40


@pytest.mark.parametrize("defect", DEFECTS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_defect_changes_only_masked_pixels(defect, seed):
    normal, _ = mk.render_sample(seed=seed)
    img, mask = mk.render_sample(seed=seed, defect=defect)
    assert mask.sum() >= 30, "defect must be visible"
    diff = np.abs(img.astype(int) - normal.astype(int)).max(axis=2)
    outside = ~binary_dilation(mask, iterations=1)
    assert diff[outside].max() <= 10
    assert diff[mask].mean() > 12


@pytest.mark.parametrize("seed", range(6))
def test_plating_recolors_the_whole_screw(seed):
    _, mask = mk.render_sample(seed=seed, defect="plating")
    obj = mk.object_mask(mk.screw_params(seed))
    assert (mask & obj).sum() > 0.8 * obj.sum()


def test_defect_variants_cover_the_reference_categories():
    variants = {d: Counter(mk.defect_variant(s, d) for s in range(120)) for d in DEFECTS}
    assert set(variants["damage"]) >= {"chip", "crush", "bend", "stripped"}
    assert set(variants["rust"]) >= {"rust", "oil"}
    assert set(variants["plating"]) >= {"brass", "black", "blue", "iridescent"}
    assert set(variants["wrong_type"]) >= {"hex", "torx", "headless", "long"}
    assert set(variants["burr"]) >= {"thread", "rim"}


def test_unknown_defect_is_rejected():
    with pytest.raises(ValueError, match="Unknown defect"):
        mk.render_sample(seed=0, defect="nope")


def test_generate_dataset_layout_and_labels():
    data = mk.generate_dataset(n_train=4, n_test_ok=2, n_per_defect=2)
    assert len(data["train"]) == 4 and all(expected_label(n) == "OK" for n, _ in data["train"])
    assert len(data["test"]) == 2 + 2 * len(DEFECTS)
    ng = [n for n, _ in data["test"] if expected_label(n) == "NG"]
    assert sorted(ng) == sorted(n for n, _ in data["masks"])
    assert "ng_wrong_type_001.png" in ng
    names = [n for n, _ in data["train"] + data["test"]]
    assert len(set(names[:4])) == 4


def test_default_size_is_within_requested_range():
    n = mk.DEFAULT_COUNTS
    total = n["n_train"] + n["n_test_ok"] + n["n_per_defect"] * len(DEFECTS)
    assert 250 <= total <= 500


def test_cli_writes_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "make_screws", "--out", str(tmp_path), "--n-train", "3", "--n-test-ok", "1", "--n-per-defect", "1",
    ])
    assert mk.main() == 0
    assert mk.NAME == "ネジ検査"
    root = tmp_path / "ネジ検査"
    assert len(list((root / "train").glob("*.png"))) == 3
    assert len(list((root / "test").glob("*.png"))) == 1 + len(DEFECTS)
    gt = sorted((root / "ground_truth").glob("*.png"))
    assert len(gt) == len(DEFECTS)
    m = np.asarray(Image.open(gt[0]))
    assert m.shape == (240, 320) and set(np.unique(m)) <= {0, 255}
