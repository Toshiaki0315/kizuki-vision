"""TDD tests for the multi-method comparison CLI (methods/compare.py)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from methods import compare
from methods.registry import discover_methods


@pytest.mark.parametrize(
    "name,expected",
    [("ok_00.png", "OK"), ("NG_01.png", "NG"), ("ng-crack.png", "NG"), ("good.png", None), ("okra.png", None)],
)
def test_expected_label_from_filename(name, expected):
    assert compare.expected_label(name) == expected


def test_registry_does_not_treat_compare_as_method():
    assert len(discover_methods()) == 14


def _items():
    rng = np.random.default_rng(3)
    train = np.clip(0.5 + rng.normal(0, 0.02, (4, 32, 32, 3)), 0, 1)
    ok = np.clip(0.5 + rng.normal(0, 0.02, (32, 32, 3)), 0, 1)
    ng = ok.copy()
    ng[8:24, 8:24] = [0.95, 0.05, 0.05]
    return train, [("ok_00.png", ok), ("ng_00.png", ng), ("x.png", ok)]


def test_compare_methods_summary_structure():
    train, tests = _items()
    report = compare.compare_methods(train, tests, method_ids=["pixel_zscore", "padim_lite"])
    assert [m["method_id"] for m in report["methods"]] == ["pixel_zscore", "padim_lite"]
    m = report["methods"][0]
    assert m["name"]["ja"] and m["name"]["en"]
    assert 0.05 <= m["auto_threshold"] <= 0.99
    assert m["fit_ms"] >= 0.0
    assert [r["image"] for r in m["results"]] == ["ok_00.png", "ng_00.png", "x.png"]
    r = m["results"][1]
    for key in ("label", "expected", "correct", "max_score", "defect_area", "inference_ms", "applied_threshold"):
        assert key in r
    assert m["results"][2]["expected"] is None and m["results"][2]["correct"] is None


def test_compare_methods_accuracy_counts_only_labeled_images():
    train, tests = _items()
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"])["methods"][0]
    labeled = [r for r in m["results"] if r["expected"] is not None]
    assert m["evaluated"] == 2
    assert m["accuracy"] == pytest.approx(sum(r["correct"] for r in labeled) / 2)
    assert m["results"][1]["label"] == "NG"


def test_compare_methods_accuracy_none_without_labels():
    train, tests = _items()
    m = compare.compare_methods(train, [("x.png", tests[0][1])], method_ids=["pixel_zscore"])["methods"][0]
    assert m["evaluated"] == 0 and m["accuracy"] is None


def test_compare_methods_manual_threshold_applies_to_all():
    train, tests = _items()
    report = compare.compare_methods(train, tests, method_ids=["pixel_zscore", "edge_diff"], threshold=0.9)
    for m in report["methods"]:
        assert all(r["applied_threshold"] == pytest.approx(0.9) for r in m["results"])


def test_compare_methods_default_runs_all_and_rejects_unknown():
    train, tests = _items()
    assert len(compare.compare_methods(train, tests[:1])["methods"]) == 14
    with pytest.raises(ValueError, match="Unknown method"):
        compare.compare_methods(train, tests, method_ids=["nope"])


def test_format_table_contains_methods_and_accuracy():
    train, tests = _items()
    report = compare.compare_methods(train, tests, method_ids=["pixel_zscore"])
    text = compare.format_table(report)
    assert "pixel_zscore" in text and "accuracy" in text.lower()
    assert "-" in compare.format_table(
        compare.compare_methods(train, tests[2:], method_ids=["pixel_zscore"])
    )


def _run(monkeypatch, capsys, *argv: str):
    monkeypatch.setattr(sys, "argv", ["compare", *argv])
    code = compare.main()
    return code, capsys.readouterr().out


def test_cli_json_output(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore,padim_lite", "--size", "32",
    )
    assert code == 0
    report = json.loads(out)
    assert [m["method_id"] for m in report["methods"]] == ["pixel_zscore", "padim_lite"]
    assert [r["image"] for r in report["methods"][0]["results"]] == ["ng_00.png", "ok_00.png", "unlabeled.png"]


def test_cli_table_output(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--format", "table",
    )
    assert code == 0
    assert "pixel_zscore" in out


def test_cli_errors(monkeypatch, capsys, tmp_path, image_dirs):
    train_dir, test_dir = image_dirs
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = _run(monkeypatch, capsys, "--train-dir", str(empty), "--test-dir", str(test_dir))
    assert code == 1 and "No training images" in json.loads(out)["error"]
    code, out = _run(monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(empty))
    assert code == 1 and "No test images" in json.loads(out)["error"]
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir), "--methods", "nope",
    )
    assert code == 1 and "Unknown method" in json.loads(out)["error"]


def test_compare_methods_reports_calibration_strategy():
    train, tests = _items()
    loo = compare.compare_methods(train, tests, method_ids=["pixel_zscore"])["methods"][0]
    assert loo["calibration"] == {"strategy": "loo", "folds": 4, "n_images": 4, "min_area": 20, "allowed_fpr": 0.0}
    ins = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], calibration="in_sample")
    assert ins["calibration"] == "in_sample"
    assert ins["methods"][0]["calibration"]["strategy"] == "in_sample"
    assert loo["auto_threshold"] >= ins["methods"][0]["auto_threshold"]


def test_cli_calibration_option(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--calibration", "in_sample",
    )
    assert code == 0
    assert json.loads(out)["methods"][0]["calibration"]["strategy"] == "in_sample"


# --- evaluation metrics -----------------------------------------------------

def test_auroc_basic_cases():
    assert compare.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compare.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert compare.auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert compare.auroc([1, 1], [0.1, 0.2]) is None


def test_iou_basic_cases():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert compare.iou(a, b) == pytest.approx(4 / 12, abs=1e-4)
    assert compare.iou(a, a) == 1.0
    assert compare.iou(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) is None


def _items_with_masks():
    train, tests = _items()
    gt = np.zeros((32, 32), dtype=bool)
    gt[8:24, 8:24] = True
    return train, tests, {"ng_00.png": gt}


def test_compare_methods_reports_threshold_free_metrics():
    train, tests, masks = _items_with_masks()
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks)["methods"][0]
    assert m["image_auroc"] == pytest.approx(1.0)
    assert m["pixel_auroc"] > 0.9
    assert 0.5 < m["mean_iou"] <= 1.0
    ng = next(r for r in m["results"] if r["image"] == "ng_00.png")
    assert ng["iou"] == pytest.approx(m["mean_iou"])
    assert next(r for r in m["results"] if r["image"] == "ok_00.png")["iou"] is None


def test_compare_methods_without_masks_has_no_pixel_metrics():
    train, tests = _items()
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"])["methods"][0]
    assert m["image_auroc"] == pytest.approx(1.0)
    assert m["pixel_auroc"] is None and m["mean_iou"] is None
    assert all(r["iou"] is None for r in m["results"])


def test_pixel_auroc_uses_only_images_with_ground_truth():
    train, tests, masks = _items_with_masks()
    extra_ng = tests[1][1].copy()
    tests = tests + [("ng_nomask.png", extra_ng)]
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks)["methods"][0]
    assert next(r for r in m["results"] if r["image"] == "ng_nomask.png")["iou"] is None
    assert m["pixel_auroc"] > 0.9


def test_load_masks_resizes_and_binarizes(tmp_path):
    from PIL import Image
    arr = np.zeros((64, 64), np.uint8)
    arr[16:48, 16:48] = 255
    Image.fromarray(arr).save(tmp_path / "ng_a.png")
    (tmp_path / "notes.txt").write_text("x")
    masks = compare.load_masks(str(tmp_path), size=32)
    assert list(masks) == ["ng_a.png"]
    assert masks["ng_a.png"].dtype == bool and masks["ng_a.png"].shape == (32, 32)
    assert masks["ng_a.png"].sum() == 16 * 16
    assert compare.load_masks(str(tmp_path / "missing"), size=32) == {}


def test_format_table_shows_metric_columns():
    train, tests, masks = _items_with_masks()
    text = compare.format_table(compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks))
    assert "img_auc" in text and "px_auc" in text and "iou" in text


def test_cli_uses_sibling_ground_truth(monkeypatch, capsys, image_dirs):
    from PIL import Image
    train_dir, test_dir = image_dirs
    gt_dir = test_dir.parent / "ground_truth"
    gt_dir.mkdir()
    gt = np.zeros((32, 32), np.uint8)
    gt[8:24, 8:24] = 255
    Image.fromarray(gt).save(gt_dir / "ng_00.png")
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--size", "32",
    )
    assert code == 0
    m = json.loads(out)["methods"][0]
    assert m["pixel_auroc"] is not None and m["mean_iou"] is not None
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--size", "32", "--gt-dir", str(test_dir.parent / "none"),
    )
    assert json.loads(out)["methods"][0]["pixel_auroc"] is None


def test_compare_calibrates_with_its_min_area():
    train, tests = _items()
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], min_area=5)["methods"][0]
    assert m["calibration"]["min_area"] == 5


def test_load_masks_accepts_width_height(tmp_path):
    from PIL import Image
    arr = np.zeros((24, 32), np.uint8)
    arr[:, 16:] = 255
    Image.fromarray(arr).save(tmp_path / "ng_a.png")
    m = compare.load_masks(str(tmp_path), size=(16, 12))["ng_a.png"]
    assert m.shape == (12, 16) and m[:, 8:].all() and not m[:, :8].any()


@pytest.mark.parametrize("seed", range(6))
def test_auroc_matches_sklearn_with_ties(seed):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    n = 500 + 300 * seed
    labels = rng.random(n) < (0.02 + 0.1 * seed)
    scores = np.round(rng.random(n) + labels * 0.3, 1 + seed % 3)  # coarse rounding -> many ties
    assert compare.auroc(labels, scores) == round(float(roc_auc_score(labels, scores)), 4)


def test_pixel_auroc_function_selects_the_same_pixels_as_compare():
    def amap(v, hot=None):
        m = np.full((4, 4), v)
        if hot:
            m[:2, :2] = hot
        return m
    gt = np.zeros((4, 4), bool)
    gt[:2, :2] = True
    masks = {"ng_a.png": gt, "ok_b.png": np.zeros((4, 4), bool)}
    items = [
        ("ng_a.png", amap(0.1, hot=0.9)),
        ("ok_b.png", amap(0.2)),
        ("ok_c.png", amap(0.3)),          # OK without a mask counts as all normal
        ("ng_nomask.png", amap(0.95)),    # NG without a mask is left out
        ("unlabeled.png", amap(0.99)),    # no expected label: left out
    ]
    # positives: 4 pixels at 0.9; negatives: 12 at 0.1 + 16 at 0.2 + 16 at 0.3
    assert compare.pixel_auroc(items, masks) == 1.0
    items[2] = ("ok_c.png", amap(0.9))  # 16 negatives tie with the positives
    assert compare.pixel_auroc(items, masks) == pytest.approx(round((28 + 0.5 * 16) / 44, 4))


def test_pixel_auroc_needs_a_defect_with_a_mask():
    items = [("ok_a.png", np.zeros((2, 2))), ("ng_b.png", np.ones((2, 2)))]
    assert compare.pixel_auroc(items, {}) is None
    assert compare.pixel_auroc([], {}) is None


def test_cli_allowed_fpr_reaches_the_calibration(monkeypatch, capsys, image_dirs):
    train_dir, test_dir = image_dirs
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--size", "32", "--allowed-fpr", "0.25",
    )
    assert code == 0
    assert json.loads(out)["methods"][0]["calibration"]["allowed_fpr"] == 0.25
    code, out = _run(
        monkeypatch, capsys, "--train-dir", str(train_dir), "--test-dir", str(test_dir),
        "--methods", "pixel_zscore", "--allowed-fpr", "1.5",
    )
    assert code == 1 and "allowed_fpr" in json.loads(out)["error"]


def test_iou_uses_the_regions_narrowed_to_the_detector_focus(monkeypatch):
    from methods.pixel_zscore import PixelZscoreDetector
    train, tests, masks = _items_with_masks()
    plain = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks)["methods"][0]
    focus = np.zeros((32, 32), dtype=bool)
    focus[8:16, :] = True  # the upper half of the defect only
    monkeypatch.setattr(PixelZscoreDetector, "focus_masks", lambda self, images, maps: [focus] * len(images))
    m = compare.compare_methods(train, tests, method_ids=["pixel_zscore"], masks=masks)["methods"][0]
    assert m["mean_iou"] == pytest.approx(0.5, abs=0.05)
    assert m["mean_iou"] < plain["mean_iou"]
    # The verdicts and the threshold-free metrics do not change.
    assert m["accuracy"] == plain["accuracy"] and m["pixel_auroc"] == plain["pixel_auroc"]


def test_pair_masks_matches_by_name_without_the_extension():
    images = ["ng_a.jpg", "ng_b.png", "ng_c.png", "ng_c.jpg", "ok_0.png"]
    pairs, unmatched = compare.pair_masks(images, ["ng_a.png", "ng_b.png", "ng_c.png", "ng_z.png"])
    # The mask with the very same file name belongs to that image only.
    assert pairs == {"ng_a.jpg": "ng_a.png", "ng_b.png": "ng_b.png", "ng_c.png": "ng_c.png"}
    assert unmatched == ["ng_z.png"]
    assert compare.pair_masks(images, []) == ({}, [])


def test_load_masks_keys_by_image_and_skips_hidden_files(tmp_path):
    from PIL import Image
    Image.fromarray(np.full((8, 8), 255, np.uint8)).save(tmp_path / "ng_a.png")
    Image.fromarray(np.full((8, 8), 255, np.uint8)).save(tmp_path / "ng_z.png")
    (tmp_path / "._ng_a.png").write_bytes(b"\x00\x05\x16\x07")
    masks = compare.load_masks(str(tmp_path), size=8, image_names=["ng_a.jpg"])
    assert list(masks) == ["ng_a.jpg"] and masks["ng_a.jpg"].all()
