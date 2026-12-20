"""tools/check_rules.py: the GUI's check rules (src/lib/consensus.ts) and the planted-mistake scenarios."""
import numpy as np
import pytest

from tools import check_rules as cr
from tools.check_rules import MethodResult as R


def test_upper_fence_needs_five_scores_and_uses_numpy_quantiles():
    assert cr.upper_fence([0.1, 0.2, 0.3, 0.4]) is None
    s = [0.1, 0.2, 0.2, 0.3, 0.9]
    q1, q3 = np.quantile(s, [0.25, 0.75])
    assert cr.upper_fence(s) == pytest.approx(q3 + 1.5 * (q3 - q1))


def test_typical_normal_is_the_90th_percentile():
    assert cr.typical_normal([i / 10 for i in range(11)]) == pytest.approx(0.9)
    assert cr.typical_normal([]) == 0.0


def r(method, img=None, pix=None, cal=(), test=(), thr=0.5):
    return R(method, list(cal), list(test), thr, image_auroc=img, pixel_auroc=pix)


class TestTrustedMethods:
    def test_good_ones_or_the_best_three(self):
        assert cr.trusted_methods([r("a", 0.95), r("b", 0.6), r("c", 0.91)]) == ["a", "c"]
        assert cr.trusted_methods([r("a", 0.7), r("b", 0.95), r("c", 0.6), r("d", 0.8), r("e")]) == ["b", "d", "a"]

    def test_prefers_pixel_auroc(self):
        rows = [r("a", 0.62, 0.99), r("b", 0.96, 0.85), r("c", 0.7, 0.95), r("d", 0.95)]
        assert cr.trusted_methods(rows) == ["a", "c", "d"]

    def test_then_keeps_those_close_to_the_best_image_auroc(self):
        rows = [r("cnn1", 0.96, 0.97), r("cnn2", 0.93, 0.98), r("pca", 0.57, 0.94), r("gmm", 0.56, 0.94), r("maha", 0.82, 0.93)]
        assert cr.trusted_methods(rows) == ["cnn1", "cnn2", "maha"]

    def test_keeps_the_best_two_when_only_one_is_close(self):
        assert cr.trusted_methods([r("a", 0.99, 0.95), r("b", 0.7, 0.95), r("c", 0.6, 0.95)]) == ["a", "b"]

    def test_every_method_without_labels(self):
        assert cr.trusted_methods([r("a"), r("b")]) == ["a", "b"]


def test_training_check_needs_half_of_the_voting_methods():
    names = ["a", "b", "c", "d", "e", "f"]
    hi = r("x", cal=[0.1, 0.1, 0.1, 0.1, 0.1, 0.9])
    lo = r("y", cal=[0.1, 0.2, 0.1, 0.2, 0.1, 0.2])
    few = r("z", cal=[0.9, 0.1, 0.1])  # under five scores: does not vote
    assert cr.training_flags([hi, lo, few], names)["f"] == (1, 2)
    assert cr.training_suspicious([hi, lo, few], names) == {"f"}
    assert cr.training_suspicious([hi, lo, lo], names) == set()


def test_label_check_counts_ok_by_verdict_and_ng_by_typical_normal():
    cal = [0.1, 0.2, 0.3, 0.3, 0.3]  # typical normal 0.3
    names = ["ng_0", "ng_1", "ok_0", "x"]
    labels = {"ng_0": "NG", "ng_1": "NG", "ok_0": "OK"}
    m = r("a", cal=cal, test=[0.3, 0.4, 0.5, 0.9], thr=0.5)
    assert cr.label_against([m], names, labels) == {"ng_0": 1, "ng_1": 0, "ok_0": 1}
    assert cr.label_suspicious([m], names, labels) == set()  # one method is not enough
    assert cr.label_suspicious([m, m], names, labels) == {"ng_0", "ok_0"}


def test_scenarios_plant_known_mistakes():
    train = ["ok_t0", "ok_t1"]
    test = ["ng_a_000.png", "ng_a_001.png", "ng_b_000.png", "ok_000.png", "ok_001.png", "ok_002.png"]
    clean = cr.make_scenario("clean", train, test, 2)
    assert clean.labels["ng_a_000.png"] == "NG" and not clean.wrong_labels and not clean.mixed_in

    swap = cr.make_scenario("swap", train, test, 2)
    assert swap.wrong_labels == {"ok_000.png", "ok_001.png", "ng_a_000.png", "ng_b_000.png"}
    assert swap.labels["ok_000.png"] == "NG" and swap.labels["ng_b_000.png"] == "OK"
    assert swap.labels["ng_a_001.png"] == "NG"

    mix = cr.make_scenario("mix", train, test, 2)
    assert mix.mixed_in == {"ok_mix_ng_a_000.png", "ok_mix_ng_b_000.png"}
    assert mix.train_names[-2:] == ["ok_mix_ng_a_000.png", "ok_mix_ng_b_000.png"]
    assert "ng_a_000.png" not in mix.test_names and "ng_a_000.png" not in mix.labels

    with pytest.raises(ValueError):
        cr.make_scenario("other", train, test, 1)


def test_run_reports_what_the_checks_found():
    train = [f"ok_t{i}" for i in range(6)]
    test = ["ng_a_000.png", "ok_000.png", "ok_001.png"]

    def fit(s):
        # Both methods: the mixed-in image scores far above the rest; ok_000 labelled NG looks normal.
        cal = [0.1, 0.12, 0.1, 0.11, 0.1, 0.12] + [0.9] * (len(s.train_names) - 6)
        scores = {"ng_a_000.png": 0.95, "ok_000.png": 0.05, "ok_001.png": 0.05}
        return [R(m, cal, [scores[n] for n in s.test_names], 0.5, image_auroc=0.9) for m in ("p", "q")]

    clean, swap, mix = cr.run(train, test, fit, ["clean", "swap", "mix"], 1)
    assert clean.training_flagged == set() and clean.label_flagged == set()
    assert swap.label_flagged == {"ok_000.png", "ng_a_000.png"} == swap.planted_labels
    assert mix.training_flagged == {"ok_mix_ng_a_000.png"}
    assert "入れ替え 2/2" in swap.line() and "混入 1/1" in mix.line() and "手法 2 (p, q)" in clean.line()


def test_main_measures_a_real_dataset(capsys):
    folder = "samples/基板配線"  # committed, ten training images
    assert cr.main([folder, "--scenarios", "clean,swap", "--plant", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"# {folder}") and "clean " in out and "入れ替え " in out


def test_main_rejects_unknown_scenarios():
    with pytest.raises(SystemExit):
        cr.main(["somewhere", "--scenarios", "clean,typo"])
