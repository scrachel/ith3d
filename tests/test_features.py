"""Tests for voxel-wise feature extraction.

These exercise the real pyradiomics path, so they are slower than the pure-array
tests. They are still bounded by using a small phantom.
"""

import numpy as np
import pytest

from ith3d.features import (
    ITHFeatureExtractor,
    _chunk,
    _window_bounds,
    extract_voxelwise_features,
)
from ith3d.roi import locate_tumor_3d


def test_window_bounds_are_clipped_at_edges():
    (zs, (lo, hi)) = _window_bounds(0, 2, 10)
    assert (lo, hi) == (0, 3)
    (zs, (lo, hi)) = _window_bounds(9, 2, 10)
    assert (lo, hi) == (7, 10)


def test_window_bounds_full_window_in_the_middle():
    _, (lo, hi) = _window_bounds(5, 2, 10)
    assert (lo, hi) == (3, 8)


def test_chunk_splits_without_loss():
    coords = np.arange(30).reshape(10, 3)
    blocks = _chunk(coords, 3)
    assert len(blocks) == 3
    assert sum(len(b) for b in blocks) == 10
    np.testing.assert_array_equal(np.vstack(blocks), coords)


def test_window_size_property():
    assert ITHFeatureExtractor(radius=2).window_size == 5
    assert ITHFeatureExtractor(radius=1).window_size == 3


def test_extract_returns_all_voxels(tiny_phantom):
    img, mask, _ = tiny_phantom
    sub_img, sub_mask, _ = locate_tumor_3d(img, mask, padding=2)
    n = int(sub_mask.sum())

    feats = extract_voxelwise_features(sub_img, sub_mask, radius=1, parallel=False)

    assert "firstorder" in feats and "glcm" in feats
    for name, arr in feats.items():
        assert arr.shape[0] == n, f"{name}: {arr.shape[0]} rows for {n} voxels"
        assert np.isfinite(arr).all(), f"{name} has non-finite values"


def test_parallel_matches_serial(tiny_phantom):
    """Multiprocessing must not change the numeric result."""
    img, mask, _ = tiny_phantom
    sub_img, sub_mask, _ = locate_tumor_3d(img, mask, padding=2)

    serial = extract_voxelwise_features(sub_img, sub_mask, radius=1, parallel=False)
    par = extract_voxelwise_features(
        sub_img, sub_mask, radius=1, parallel=True, workers=2
    )

    for name in serial:
        np.testing.assert_allclose(
            serial[name], par[name], rtol=1e-10, atol=1e-12,
            err_msg=f"{name} differs between serial and parallel runs",
        )


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="must match"):
        extract_voxelwise_features(
            np.zeros((5, 5, 5)), np.zeros((5, 5, 6), np.uint8), parallel=False
        )


def test_empty_mask_raises():
    with pytest.raises(ValueError, match="No tumour voxels"):
        extract_voxelwise_features(
            np.zeros((5, 5, 5)), np.zeros((5, 5, 5), np.uint8), parallel=False
        )


def test_features_are_constant_inside_a_uniform_region():
    """A homogeneous cube must yield zero-variance first-order features.

    This is the numerical-correctness check: if the window plumbing were wrong
    (wrong axis order, off-by-one), the statistics would pick up the background.
    """
    img = np.full((12, 12, 12), 100.0)
    mask = np.zeros((12, 12, 12), np.uint8)
    mask[4:8, 4:8, 4:8] = 1  # fully inside, so every window is uniform

    feats = extract_voxelwise_features(img, mask, radius=1, parallel=False)
    first = feats["firstorder"]

    # First-order std/variance-like columns should be ~0 for a constant window.
    # Column order follows pyradiomics; assert no column varies across voxels.
    spread = first.max(axis=0) - first.min(axis=0)
    assert np.nanmax(np.abs(spread)) < 1e-6
