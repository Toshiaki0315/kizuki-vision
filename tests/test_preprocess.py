"""TDD tests for methods/preprocess.py (pose alignment of a single object)."""
from __future__ import annotations

import numpy as np
import pytest

from methods import preprocess as pp
from methods.registry import discover_methods

BG = np.array([0.45, 0.47, 0.50])
H, W = 96, 128


def _screw(angle_deg=0.0, dx=0.0, dy=0.0, marker=False):
    """A light 'screw' on a gray table: round head at one end, long thin shank."""
    img = np.tile(BG, (H, W, 1)).astype(float)
    mask = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    a = np.deg2rad(angle_deg)
    u = (xx - (W / 2 + dx)) * np.cos(a) + (yy - (H / 2 + dy)) * np.sin(a)  # along the axis
    v = -(xx - (W / 2 + dx)) * np.sin(a) + (yy - (H / 2 + dy)) * np.cos(a)
    head = (u + 22) ** 2 + v ** 2 <= 12 ** 2
    shank = (u >= -22) & (u <= 30) & (np.abs(v) <= 4)
    img[head | shank] = [0.8, 0.8, 0.82]
    if marker:
        mask = (np.abs(u - 20) <= 3) & (np.abs(v) <= 3)
        img[mask] = [0.9, 0.2, 0.2]
    return img, mask


def test_not_registered_as_a_method():
    assert "preprocess" not in discover_methods()


def test_foreground_is_the_object_not_the_table():
    img, _ = _screw(30)
    fg = pp.foreground_mask(img)
    obj = np.any(np.abs(img - BG) > 0.1, axis=-1)
    assert (obj & ~fg).sum() <= 0.02 * obj.sum()  # nothing of the object is lost
    assert (fg & obj).sum() / (fg | obj).sum() > 0.8  # only the head/shank corner gets filled


@pytest.mark.parametrize("angle,dx,dy", [(0, 0, 0), (37, 10, -6), (120, -15, 8), (200, 5, 5), (305, -8, -10)])
def test_any_pose_ends_up_the_same(angle, dx, dy):
    ref, _ = pp.align(_screw(0)[0])
    out, _ = pp.align(_screw(angle, dx, dy)[0])
    assert out.shape == ref.shape
    assert np.abs(out - ref).mean() < 0.01


def test_head_ends_up_on_the_left():
    out, _ = pp.align(_screw(160)[0])
    fg = np.any(np.abs(out - BG) > 0.1, axis=-1)
    left, right = fg[:, : W // 2].sum(), fg[:, W // 2:].sum()
    assert left > 1.5 * right


def test_mask_follows_the_image():
    img, mask = _screw(75, 6, -4, marker=True)
    out, out_mask = pp.align(img, mask)
    assert out_mask.dtype == bool and out_mask.shape == (H, W)
    assert out_mask.sum() == pytest.approx(mask.sum(), rel=0.2)
    red = (out[..., 0] > 0.7) & (out[..., 1] < 0.4)
    assert (red & out_mask).sum() / out_mask.sum() > 0.8


def test_uncovered_corners_get_the_table_colour():
    out, _ = pp.align(_screw(45)[0])
    np.testing.assert_allclose(out[0, 0], BG, atol=0.02)


def test_image_without_an_object_is_left_alone():
    img = np.tile(BG, (H, W, 1))
    out, mask = pp.align(img, np.zeros((H, W), bool))
    np.testing.assert_array_equal(out, img)
    assert not mask.any()


def test_apply_by_name():
    img, _ = _screw(30)
    np.testing.assert_array_equal(pp.apply("none", img)[0], img)
    assert np.abs(pp.apply("align", img)[0] - pp.align(img)[0]).max() == 0
    with pytest.raises(ValueError):
        pp.apply("blur", img)
    assert pp.PREPROCESSING == ("none", "align")
