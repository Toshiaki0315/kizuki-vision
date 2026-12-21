"""TDD tests for per-defect bounding boxes (connected components)."""
from __future__ import annotations

import numpy as np
import pytest

from methods.base import VisualAnomalyDetectorBase, VisualMethodMetadata, extract_bboxes


def _mask(h: int = 20, w: int = 20) -> np.ndarray:
    return np.zeros((h, w), dtype=bool)


def test_two_separate_regions_give_two_boxes_sorted_by_area():
    m = _mask()
    m[1:3, 1:3] = True      # area 4
    m[10:15, 12:18] = True  # area 30
    assert extract_bboxes(m, min_area=1) == [
        {"x": 12, "y": 10, "w": 6, "h": 5, "area": 30},
        {"x": 1, "y": 1, "w": 2, "h": 2, "area": 4},
    ]


def test_min_area_is_applied_per_region():
    m = _mask()
    m[1:3, 1:3] = True      # area 4 -> dropped
    m[10:15, 12:18] = True  # area 30 -> kept
    boxes = extract_bboxes(m, min_area=10)
    assert [b["area"] for b in boxes] == [30]


def test_scattered_noise_pixels_do_not_form_a_defect():
    m = _mask()
    m[::4, ::4] = True  # 25 isolated pixels, total area >= min_area
    assert m.sum() >= 20
    assert extract_bboxes(m, min_area=20) == []


def test_diagonal_pixels_are_connected_by_default():
    m = _mask()
    for i in range(5):
        m[i, i] = True
    assert extract_bboxes(m, min_area=1) == [{"x": 0, "y": 0, "w": 5, "h": 5, "area": 5}]
    assert len(extract_bboxes(m, min_area=1, connectivity=4)) == 5


def test_invalid_connectivity_raises():
    with pytest.raises(ValueError, match="connectivity"):
        extract_bboxes(_mask(), connectivity=6)


def test_score_map_adds_max_score_per_box():
    m = _mask()
    m[1:3, 1:3] = True
    m[10:15, 12:18] = True
    smap = np.zeros(m.shape)
    smap[2, 2] = 0.7
    smap[12, 14] = 0.9
    boxes = extract_bboxes(m, min_area=1, score_map=smap)
    assert [b["max_score"] for b in boxes] == [0.9, 0.7]


def test_empty_mask_gives_no_boxes():
    assert extract_bboxes(_mask(), min_area=1) == []


class _FixedMapDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="_fixed", category="test", name_ja="t", name_en="t", summary_ja="t", summary_en="t",
        algorithm_ja="t", algorithm_en="t", pros_ja=[], pros_en=[], cons_ja=[], cons_en=[],
    )

    def __init__(self, amap: np.ndarray) -> None:
        super().__init__()
        self.amap = amap

    def fit(self, normal_images):
        return self

    def score_map(self, image):
        return self.amap


def test_detect_returns_one_box_per_defect_and_consistent_area():
    amap = np.zeros((32, 32))
    amap[2:7, 2:7] = 0.8       # area 25
    amap[20:30, 20:24] = 0.95  # area 40
    amap[0, 31] = 0.9          # isolated pixel, below min area
    res = _FixedMapDetector(amap).detect(np.zeros((32, 32, 3)), score_threshold=0.5, min_defect_area=20)
    assert res["label"] == "NG"
    assert [(b["area"], b["max_score"]) for b in res["bboxes"]] == [(40, 0.95), (25, 0.8)]
    assert res["defect_area"] == 65


def test_detect_noise_only_is_ok_with_zero_defect_area():
    amap = np.zeros((32, 32))
    amap[::4, ::4] = 0.9
    res = _FixedMapDetector(amap).detect(np.zeros((32, 32, 3)), score_threshold=0.5, min_defect_area=20)
    assert res["label"] == "OK"
    assert res["bboxes"] == [] and res["defect_area"] == 0


# --- defect_mask / anomaly_map ----------------------------------------------

def test_defect_mask_keeps_only_regions_meeting_min_area():
    from methods.base import defect_mask
    m = _mask()
    m[1:3, 1:3] = True      # area 4 -> dropped
    m[10:15, 12:18] = True  # area 30 -> kept
    out = defect_mask(m, min_area=10)
    assert out.dtype == bool and out.sum() == 30 and out[10:15, 12:18].all()
    assert not defect_mask(_mask(), min_area=1).any()


def test_defect_mask_matches_bbox_areas():
    from methods.base import defect_mask
    rng = np.random.default_rng(0)
    m = rng.random((40, 40)) > 0.7
    assert defect_mask(m, min_area=5).sum() == sum(b["area"] for b in extract_bboxes(m, min_area=5))


def test_anomaly_map_is_clipped_public_score_map():
    amap = np.full((8, 8), 2.0)
    amap[0, 0] = np.nan
    out = _FixedMapDetector(amap).anomaly_map(np.zeros((8, 8, 3)))
    assert out[0, 0] == 0.0 and out[1, 1] == 1.0


def test_bboxes_with_a_focus_stay_one_per_region():
    m = _mask()
    m[2:8, 2:12] = True       # area 60, narrowed to two separate pieces
    m[12:18, 12:18] = True    # area 36, one focus pixel: kept whole
    focus = _mask()
    focus[2:8, 2:4] = True
    focus[2:8, 10:12] = True
    focus[12, 12] = True
    boxes = extract_bboxes(m, min_area=20, score_map=np.where(focus, 0.6, 0.9), focus=focus)
    assert [(b["x"], b["y"], b["w"], b["h"], b["area"]) for b in boxes] == [(12, 12, 6, 6, 36), (2, 2, 10, 6, 24)]
    assert boxes[1]["max_score"] == 0.6
