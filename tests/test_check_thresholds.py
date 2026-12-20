"""tools/check_thresholds.py: rules for the auto threshold, compared on labelled test images."""
import numpy as np
import pytest

from methods.base import compute_auto_threshold
from tools import check_thresholds as ct
from tools.check_thresholds import Outcome


def test_rates_count_found_defects_and_flagged_normals():
    scores = [0.9, 0.4, 0.6, 0.2]
    labels = [True, True, False, False]
    assert ct.rates(scores, labels, 0.5) == (0.5, 0.5)
    assert ct.rates(scores, labels, 0.95) == (0.0, 0.0)
    assert ct.rates(scores, labels, 0.4) == (1.0, 0.5)  # at the threshold is NG
    assert ct.rates([0.9], [True], 0.5) == (1.0, None)
    assert ct.rates([0.1], [False], 0.5) == (None, 0.0)


def test_balanced_accuracy_needs_both_kinds():
    assert ct.balanced(1.0, 0.5) == pytest.approx(0.75)
    assert ct.balanced(None, 0.0) is None
    assert ct.balanced(1.0, None) is None


def test_pixel_max_threshold_ignores_the_min_area():
    spot = np.zeros((8, 8))
    spot[0, 0] = 0.8  # one hot pixel: no region of 4 px, so the region rule ignores it
    flat = np.full((8, 8), 0.3)
    assert ct.pixel_max_threshold([spot, flat], 0.0) == pytest.approx(0.8 + 1e-6)
    many = [spot] + [flat] * 20  # more than SMALL_CALIBRATION: the region rule alone
    assert compute_auto_threshold(many, min_area=4) == pytest.approx(0.3 + 1e-6)
    # Like the region rule: allowed false positives skip the highest maps, clipped to [0.05, 0.99].
    assert ct.pixel_max_threshold([spot, flat], 0.5) == pytest.approx(0.3 + 1e-6)
    assert ct.pixel_max_threshold([np.zeros((2, 2))], 0.0) == 0.05
    assert ct.pixel_max_threshold([np.ones((2, 2))], 0.0) == 0.99
    assert ct.pixel_max_threshold([], 0.0) == 0.5


def test_oracle_threshold_is_the_best_balanced_accuracy_on_the_test_images():
    scores = [0.9, 0.7, 0.6, 0.2]
    labels = [True, True, False, False]
    thr = ct.oracle_threshold(scores, labels)
    assert ct.rates(scores, labels, thr) == (1.0, 0.0)
    assert 0.6 < thr <= 0.7
    # Overlapping: the best trade-off, ties going to the higher threshold (fewer false positives).
    assert ct.oracle_threshold([0.5, 0.8, 0.3], [True, False, False]) == pytest.approx(0.5)
    assert ct.oracle_threshold([0.4], [True]) == pytest.approx(0.4)


def test_summary_per_rule():
    rows = [
        Outcome("a", "region", 0.5, 1.0, 0.0),
        Outcome("b", "region", 0.5, 0.5, 0.4),
        Outcome("a", "pixel_max", 0.9, 0.5, 0.0),
        Outcome("b", "pixel_max", 0.9, None, 0.1),
    ]
    s = ct.summarize(rows)
    assert s["region"] == pytest.approx({"balanced": 0.775, "recall": 0.75, "fpr": 0.2, "worst_fpr": 0.4})
    assert s["pixel_max"]["balanced"] == pytest.approx(0.75)  # only a counts: b has no defects
    assert s["pixel_max"]["recall"] == pytest.approx(0.5)
    assert s["pixel_max"]["worst_fpr"] == pytest.approx(0.1)


def test_generated_sets_have_the_requested_sizes_and_are_reproducible():
    sets = ct.generated_sets(["基板配線"], seed=3, n_train=4, n_test_ok=2, n_per_defect=1)
    (name, train, tests), = sets
    assert name == "基板配線 (seed 3)"
    assert train.shape == (4, 64, 64, 3)
    assert 0.0 <= train.min() and train.max() <= 1.0
    assert [n for n, _ in tests][:2] == ["ok_00.png", "ok_01.png"]
    assert len(tests) == 2 + 3  # one of each of the three defects
    again = ct.generated_sets(["基板配線"], seed=3, n_train=4, n_test_ok=2, n_per_defect=1)
    assert np.array_equal(again[0][1], train)
    with pytest.raises(ValueError, match="Unknown dataset"):
        ct.generated_sets(["none"], seed=0, n_train=1, n_test_ok=1, n_per_defect=1)


def test_every_rule_for_a_method_on_a_small_set():
    (_, train, tests), = ct.generated_sets(["金属キズ"], seed=1, n_train=6, n_test_ok=4, n_per_defect=2)
    out = ct.evaluate_method("pixel_zscore", train, tests, min_area=20, allowed_fpr=0.0)
    assert [o.rule for o in out] == list(ct.RULES)
    by = {o.rule: o for o in out}
    # The oracle sees the answers: never worse than a rule that does not.
    assert all(by["oracle"].balanced >= o.balanced - 1e-9 for o in out)
    # In-sample maps look more normal than held-out ones: a lower (or equal) threshold.
    assert by["in_sample"].threshold <= by["region"].threshold + 1e-9
    # One hot pixel lifts the pixel-max rule but not the region rule.
    assert by["pixel_max"].threshold >= by["region"].threshold - 1e-9


def test_main_prints_each_method_and_the_summary(capsys):
    code = ct.main(["--generate", "織物,Metal-Scratch", "--seed", "2", "--n-train", "5", "--n-test-ok", "3",
                    "--n-per-defect", "1", "--methods", "pixel_zscore,padim_lite"])
    assert code == 0
    out = capsys.readouterr().out
    assert "織物 (seed 2)" in out and "金属キズ (seed 2)" in out
    assert "全 2 データセット" in out
    assert "pixel_zscore" in out and "padim_lite" in out
    assert "平均" in out and "最悪の誤検出率" in out


def test_main_reads_a_dataset_folder(capsys, tmp_path):
    from tools.make_samples import generate_dataset, write_dataset

    root = write_dataset(tmp_path, "set", generate_dataset("PCB-Trace", 4, n_train=4, n_test_ok=2, n_per_defect=1))
    assert ct.main([str(root), "--methods", "pixel_zscore", "--rules", "region,oracle"]) == 0
    out = capsys.readouterr().out
    assert "pixel_max" not in out
    assert "region" in out and "oracle" in out


def test_main_rejects_unknown_rules_and_methods():
    with pytest.raises(SystemExit):
        ct.main(["--generate", "織物", "--rules", "best"])
    with pytest.raises(SystemExit):
        ct.main(["--generate", "織物", "--methods", "nothing"])
    with pytest.raises(SystemExit):
        ct.main([])  # a folder or --generate
