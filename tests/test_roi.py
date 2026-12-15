"""Tests for ROI geometry: bounding box, cropping, and write-back."""

import numpy as np
import pytest

from ith3d.roi import (
    _bbox_3d,
    locate_tumor_3d,
    matrix_copy_to_point,
    reconstruct_label_map,
    tumour_volume,
)


def test_bbox_matches_occupied_region():
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[3:6, 4:7, 2:5] = 1
    box = _bbox_3d(mask, padding=0)
    assert [s.start for s in box] == [3, 4, 2]
    assert [s.stop for s in box] == [6, 7, 5]


def test_bbox_padding_is_applied():
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[4:6, 4:6, 4:6] = 1
    box = _bbox_3d(mask, padding=2)
    assert [s.start for s in box] == [2, 2, 2]
    assert [s.stop for s in box] == [8, 8, 8]


def test_bbox_is_clipped_at_volume_edge():
    """Padding larger than the margin must not produce out-of-range indices."""
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[0:2, 0:2, 0:2] = 1
    box = _bbox_3d(mask, padding=5)
    assert all(s.start >= 0 for s in box)
    assert all(s.stop <= 10 for s in box)
    # Must not raise when used to index the array.
    _ = mask[box]


def test_locate_tumor_3d_preserves_content_and_offset():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(20, 20, 20))
    mask = np.zeros((20, 20, 20), np.uint8)
    mask[5:9, 6:11, 7:12] = 1

    sub_img, sub_mask, target = locate_tumor_3d(img, mask, padding=1)

    assert target == (4, 5, 6)
    assert sub_mask.shape == sub_img.shape
    # Round-trip: pasting the crop back reproduces the original.
    rebuilt = reconstruct_label_map(mask, sub_mask, target)
    np.testing.assert_array_equal(rebuilt, mask)
    # Image content must be identical inside the crop.
    z, y, x = target
    np.testing.assert_array_equal(
        sub_img, img[z : z + sub_img.shape[0], y : y + sub_img.shape[1], x : x + sub_img.shape[2]]
    )


def test_shapes_must_match():
    with pytest.raises(ValueError, match="does not match"):
        locate_tumor_3d(np.zeros((5, 5, 5)), np.zeros((5, 5, 6)))


def test_empty_mask_raises():
    with pytest.raises(ValueError, match="empty"):
        locate_tumor_3d(np.zeros((5, 5, 5)), np.zeros((5, 5, 5), np.uint8))


def test_matrix_copy_out_of_bounds_raises():
    raw = np.zeros((5, 5, 5), np.uint8)
    block = np.ones((3, 3, 3), np.uint8)
    with pytest.raises(ValueError, match="Cannot place"):
        matrix_copy_to_point(raw, block, (4, 4, 4))


def test_matrix_copy_places_block_exactly():
    raw = np.zeros((10, 10, 10), np.uint8)
    block = np.arange(8).reshape(2, 2, 2).astype(np.uint8)
    matrix_copy_to_point(raw, block, (3, 4, 5))
    np.testing.assert_array_equal(raw[3:5, 4:6, 5:7], block)


def test_tumour_volume_counts_foreground():
    mask = np.zeros((5, 5, 5), np.uint8)
    mask[0, 0, 0] = 1
    mask[1, 1, 1] = 2
    assert tumour_volume(mask) == 2
