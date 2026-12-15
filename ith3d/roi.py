"""ROI (region of interest) geometry: bounding box extraction and label map write-back.

The culling + padding logic here is the 2D->3D generalisation of ``locate_tumor``
from ITHscore (MIT, (c) 2021 Jackie).

Why the bounding box matters: radiomic feature extraction is run per tumour
voxel, so keeping the volume at whole-CT size multiplies both the memory
footprint and the amount of data moved per voxel. Cropping to the bounding box
turns an O(N_volume) problem into an O(N_tumour) one.
"""

from __future__ import annotations

import numpy as np


def _bbox_3d(mask: np.ndarray, padding: int) -> tuple[slice, slice, slice]:
    """Return a padded bounding-box slice for the non-zero region of ``mask``.

    The box is clipped to the array bounds, so ``padding`` may exceed the
    available margin at the volume edge without producing out-of-range indices.
    """
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {mask.shape}")

    occupied = np.argwhere(mask > 0)
    if occupied.size == 0:
        raise ValueError("Mask is empty: no foreground voxels to analyse.")

    lo = occupied.min(axis=0)
    hi = occupied.max(axis=0) + 1

    lo = np.maximum(lo - padding, 0)
    hi = np.minimum(hi + padding, mask.shape)

    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def locate_tumor_3d(
    img: np.ndarray,
    mask: np.ndarray,
    padding: int = 2,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Crop the tumour region (plus padding) out of a 3D volume.

    Args:
        img: Full 3D image volume.
        mask: Binary mask, same shape as ``img``.
        padding: Voxels of margin to keep on each side.

    Returns:
        ``(sub_img, sub_mask, target_point)`` where ``target_point`` is the
        (z, y, x) offset of the crop inside the original volume.
    """
    if img.shape != mask.shape:
        raise ValueError(
            f"Image shape {img.shape} does not match mask shape {mask.shape}."
        )

    box = _bbox_3d(mask, padding)
    sub_img = img[box]
    sub_mask = mask[box]
    target_point = tuple(int(s.start) for s in box)

    return sub_img, sub_mask, target_point


def matrix_copy_to_point(
    raw_mat: np.ndarray,
    mini_mat: np.ndarray,
    target_point: tuple[int, int, int] | list[int],
) -> np.ndarray:
    """Paste ``mini_mat`` into ``raw_mat`` with its top-left corner at ``target_point``."""
    z, y, x = (int(t) for t in target_point)
    dz, dy, dx = mini_mat.shape
    if raw_mat.shape[0] < z + dz or raw_mat.shape[1] < y + dy or raw_mat.shape[2] < x + dx:
        raise ValueError(
            f"Cannot place block of shape {mini_mat.shape} at {target_point} "
            f"inside volume of shape {raw_mat.shape}."
        )
    raw_mat[z : z + dz, y : y + dy, x : x + dx] = mini_mat
    return raw_mat


def reconstruct_label_map(
    mask: np.ndarray,
    label_map: np.ndarray,
    target_point: tuple[int, int, int] | list[int],
) -> np.ndarray:
    """Place a cropped label map back into a full-size volume.

    The output has the same shape as ``mask`` so it can be written with the
    original image geometry.
    """
    raw_mat = np.zeros(mask.shape, dtype=label_map.dtype)
    return matrix_copy_to_point(raw_mat, label_map, target_point)


def tumour_volume(mask: np.ndarray) -> int:
    """Number of foreground voxels (used to route the min-area scoring branch)."""
    return int(np.count_nonzero(mask))
