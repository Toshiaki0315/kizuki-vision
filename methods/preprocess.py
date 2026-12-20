"""Preprocessing applied to every image (and ground-truth mask) before a method sees it.

``align`` puts a single elongated object (a screw on a table) into a standard pose:
its principal axis horizontal, the heavier end (the head) on the left and its
centre of mass in the middle of the image. Pixel-aligned methods only work when
the same part of the object is at the same pixel in every image, so this shows
how much a simple preprocessing step can matter.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import (
    affine_transform, binary_closing, binary_erosion, binary_fill_holes, binary_opening, label, uniform_filter,
)

PREPROCESSING = ("none", "align")
BORDER = 2  # pixels along the image border that estimate the table colour
WINDOW = 5  # local texture window (pixels)
MIN_TEXTURE = 0.02  # local standard deviation that counts as object texture...
TEXTURE_FACTOR = 4.0  # ...and at least this many times the table's own (median) noise
COLOUR_DISTANCE = 0.25  # colour distance from the table that counts as object


def _background(img: np.ndarray) -> np.ndarray:
    border = np.concatenate([
        img[:BORDER].reshape(-1, 3), img[-BORDER:].reshape(-1, 3),
        img[:, :BORDER].reshape(-1, 3), img[:, -BORDER:].reshape(-1, 3),
    ])
    return np.median(border, axis=0)


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """The largest connected region that stands out from the table, holes filled.

    A pixel stands out by texture (local standard deviation well above the
    table's noise; catches a metal object close to the table colour) or by
    colour (far from the table colour).
    """
    gray = img.mean(axis=-1)
    mean = uniform_filter(gray, WINDOW)
    local_std = np.sqrt(np.maximum(uniform_filter(gray * gray, WINDOW) - mean * mean, 0.0))
    noise = float(np.median(local_std))
    dist = np.linalg.norm(img - _background(img), axis=-1)
    fg = (local_std > max(MIN_TEXTURE, TEXTURE_FACTOR * noise)) | (dist > COLOUR_DISTANCE)
    fg = binary_closing(fg, iterations=2)
    fg = binary_opening(fg, iterations=1)
    labels, n = label(fg)
    if n == 0:
        return fg
    sizes = np.bincount(labels.ravel())[1:]
    region = binary_fill_holes(labels == (int(np.argmax(sizes)) + 1))
    # The texture window reaches WINDOW // 2 pixels past the object's edge: take that back.
    shrunk = binary_erosion(region, iterations=WINDOW // 2)
    return shrunk if shrunk.any() else region


def _pose(fg: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """(cy, cx, ux, uy): centre of mass and unit axis pointing from the head to the tip."""
    ys, xs = np.nonzero(fg)
    if len(xs) < 3:
        return None
    cy, cx = ys.mean(), xs.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    _, vecs = np.linalg.eigh(cov)
    ux, uy = vecs[:, -1]  # principal axis (largest eigenvalue)
    proj = (xs - cx) * ux + (ys - cy) * uy
    # The thin tip forms the long tail of the projection: point the axis at it.
    if np.mean(proj ** 3) < 0:
        ux, uy = -ux, -uy
    return float(cy), float(cx), float(ux), float(uy)


def align(img: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """``img`` (H, W, 3) in the standard pose, and ``mask`` moved the same way."""
    pose = _pose(foreground_mask(img))
    if pose is None:
        return img, mask
    cy, cx, ux, uy = pose
    h, w = img.shape[:2]
    oy, ox = (h - 1) / 2.0, (w - 1) / 2.0
    # Output (row, col) -> input (row, col): rotate the output x axis onto (ux, uy).
    matrix = np.array([[ux, uy], [-uy, ux]])
    offset = np.array([cy, cx]) - matrix @ np.array([oy, ox])
    bg = _background(img)
    out = np.stack([
        affine_transform(img[..., c], matrix, offset=offset, order=1, mode="constant", cval=float(bg[c]))
        for c in range(img.shape[2])
    ], axis=-1)
    out_mask = None
    if mask is not None:
        out_mask = affine_transform(mask.astype(np.uint8), matrix, offset=offset, order=0, mode="constant", cval=0) > 0
    return out, out_mask


def apply(name: str, img: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if name == "none":
        return img, mask
    if name == "align":
        return align(img, mask)
    raise ValueError(f"Unknown preprocessing: {name}")
