"""TDD tests for PatchCore-Lite's reference distances (nearest patch of another image)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from methods.base import ScoreScale
from methods.patchcore_lite import PatchcoreLiteDetector, nearest_other_distances


def _brute_force(per_image):
    return np.concatenate([
        cKDTree(np.vstack(per_image[:i] + per_image[i + 1:])).query(vecs)[0]
        for i, vecs in enumerate(per_image)
    ])


@pytest.mark.parametrize("k", [1, 2, 8])
def test_matches_one_tree_per_held_out_image(k):
    rng = np.random.default_rng(0)
    per_image = [rng.uniform(0, 1, (30, 3)) for _ in range(6)]
    np.testing.assert_array_equal(nearest_other_distances(per_image, k=k), _brute_force(per_image))


def test_skips_neighbours_from_the_same_image():
    # Every image is many copies of one colour, so the k nearest neighbours of a patch
    # are all from its own image and the search has to widen.
    per_image = [np.full((20, 3), v) for v in (0.1, 0.5, 0.55, 0.9)]
    out = nearest_other_distances(per_image, k=1)
    np.testing.assert_allclose(out, _brute_force(per_image))
    assert out[0] == pytest.approx(0.4 * np.sqrt(3))


def test_images_of_different_patch_counts():
    rng = np.random.default_rng(1)
    per_image = [rng.uniform(0, 1, (n, 3)) for n in (5, 12, 1, 9)]
    np.testing.assert_array_equal(nearest_other_distances(per_image, k=2), _brute_force(per_image))


def test_fit_reference_scale_is_unchanged():
    rng = np.random.default_rng(2)
    imgs = rng.uniform(0.3, 0.7, (5, 16, 16, 3))
    det = PatchcoreLiteDetector().fit(imgs)
    per_image = [det._patches(im, 4)[0] for im in imgs]
    assert det.scale_ == ScoreScale.fit([_brute_force(per_image)], 2.0)


def test_needs_at_least_two_images():
    with pytest.raises(ValueError):
        nearest_other_distances([np.zeros((4, 3))])


def test_nearest_normal_names_the_training_patch_compared_with():
    # Four flat normal images; only the third one has a blue square, at another place.
    train = np.stack([np.full((16, 16, 3), v) for v in (0.40, 0.45, 0.50, 0.55)])
    train[2, 8:12, 4:8] = [0.1, 0.1, 0.8]
    test = np.full((16, 16, 3), 0.45)
    test[0:4, 12:16] = [0.0, 0.0, 1.0]
    det = PatchcoreLiteDetector().fit(train)
    images = np.stack([test, train[1]])
    near = det.nearest_normal(images, det.anomaly_maps(images))
    assert near[0] == {"index": 2, "box": [4, 8, 4, 4], "at": [12, 0, 4, 4]}
    assert near[1] is None  # nothing stands out: no place to compare
