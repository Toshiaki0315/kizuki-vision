"""The TypeScript thresholding port is tested against a fixture made by methods/base.py."""
from tools import gen_ts_parity


def test_ts_parity_fixture_is_up_to_date():
    assert gen_ts_parity.FIXTURE.read_text() == gen_ts_parity.render(), (
        "Run `.venv/bin/python -m tools.gen_ts_parity` and commit the fixture."
    )


def test_fixture_covers_regions_hot_pixels_and_diagonals():
    data = gen_ts_parity.build()
    blob = [c for c in data["bbox_cases"] if c["map"] == "blob"]
    assert {len(c["bboxes"]) for c in blob} >= {1, 2, 3, 5}
    diag = next(c for c in data["bbox_cases"] if c["map"] == "diag" and c["threshold"] == 0.75 and c["min_area"] == 12)
    assert len(diag["bboxes"]) == 1 and diag["bboxes"][0]["area"] == 12
    assert len({c["auto_threshold"] for c in data["auto_threshold"]["cases"]}) > 1
