"""TDD tests for Kizuki-Vision visual anomaly detectors."""
from __future__ import annotations

import numpy as np
import pytest

from methods.registry import discover_methods, list_method_metadata


def test_registry_has_13_methods():
    assert len(discover_methods()) == 14


def test_metadata_bilingual():
    for m in list_method_metadata():
        assert "ja" in m["name"] and "en" in m["name"]
        assert "ja" in m["summary"] and "en" in m["summary"]


def test_every_method_has_a_short_bilingual_tag():
    for m in list_method_metadata():
        assert m["tag"]["ja"] and m["tag"]["en"], m["id"]
        assert len(m["tag"]["ja"]) <= 14 and len(m["tag"]["en"]) <= 32, m["id"]


@pytest.mark.parametrize("method_id", list(discover_methods().keys()))
def test_visual_detector_smoke(method_id: str):
    rng = np.random.default_rng(42)
    train_imgs = np.clip(0.5 + rng.normal(0, 0.02, (4, 32, 32, 3)), 0, 1)
    test_ng = np.clip(0.5 + rng.normal(0, 0.02, (32, 32, 3)), 0, 1)
    test_ng[10:22, 10:22] = [0.95, 0.05, 0.05]

    cls = discover_methods()[method_id]
    det = cls().fit(train_imgs)
    res = det.detect(test_ng, score_threshold=0.2, min_defect_area=10)
    assert res["method_id"] == method_id
    assert 0.0 <= res["max_score"] <= 1.0
    assert res["label"] in {"OK", "NG"}
