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


def test_fixture_does_not_depend_on_the_last_digits():
    """``inv_cdf`` differs in the last digit between Python versions (3.12 in CI, 3.13 here)."""
    data = gen_ts_parity.build()
    values = [q["z"] for q in data["normal_quantiles"]] + [b["bound"] for b in data["normal_bounds"] if b["bound"] is not None]
    assert all(v == round(v, 12) for v in values)


def test_fixture_covers_a_focus_too_small_to_narrow_to():
    cases = gen_ts_parity.build()["refine_cases"]
    whole = [c for c in cases if c["map"] == c["focus"] == "blob"]
    assert len(whole) == 1 and sum(whole[0]["mask"]) == sum(b["area"] for b in whole[0]["bboxes"]) >= 12
