"""methods/self_test.py: every method once through the engine, as after building the app's engine."""
import json

from methods import gui_server as gs
from methods import self_test

DATASET = "samples/基板配線"  # committed, ten test images


def test_real_methods_run_through_the_engine():
    assert self_test.check(DATASET, ["padim_lite", "pca_patch"]) == {}


def test_unknown_method_fails():
    failed = self_test.check(DATASET, ["no_such_method"])
    assert list(failed) == ["no_such_method"]


def test_exceptions_and_bad_answers_are_failures(monkeypatch):
    answers = {
        "boom": RuntimeError("libtorch missing"),
        "none": {"ok": True, "result": {"images": []}},
        "empty": {"ok": True, "result": {"images": [{"image": "ng_0.png", "anomaly_map": ""}]}},
        "good": {"ok": True, "result": {"images": [{"image": "ok_0.png", "anomaly_map": "AAD//w=="}]}},
    }

    def fake(req, state):
        a = answers[req["method"]]
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(gs, "handle", fake)
    failed = self_test.check(DATASET, list(answers))
    assert failed == {
        "boom": "RuntimeError: libtorch missing",
        "none": "no test images",
        "empty": "empty anomaly map for ng_0.png",
    }


def test_map_values_decode_like_the_gui():
    assert list(self_test._map_values("AAD//w==")) == [0.0, 1.0]


def test_main_prints_one_json_line_and_exits_by_the_result(capsys):
    assert self_test.main([DATASET, "--methods", "padim_lite"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "methods": 1, "failed": {}}
    assert self_test.main([DATASET, "--methods", "nope"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and list(out["failed"]) == ["nope"]
