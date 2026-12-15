"""ITH scoring from a voxel-level label map.

The score rewards sub-regions that are both numerous and spatially fragmented:
for each cluster we take the size of its largest connected component divided by
the number of components, sum over clusters, and normalise by tumour volume.

Original 2D formulation: ITHscore.calITHscore (MIT, (c) 2021 Jackie).
The 3D version uses 18-connectivity, i.e. ``generate_binary_structure(3, 2)``:
two voxels are joined when they share a face *or* an edge. Note that this is
*not* 26-connectivity -- that requires ``connectivity=3`` (face + edge + corner).
The value 2 is the direct generalisation of the 2D ``(2, 2)`` call in the
original code, which yields 8-connectivity in 2D.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# 18-neighbourhood connectivity in 3D (face + edge sharing).
# Kept at 2 to match the original 2D (2, 2) call; see the module docstring.
CONNECTIVITY_3D = ndimage.generate_binary_structure(3, 2)


def label_components(binary_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 18-connected components of a 3D binary mask."""
    labelled, count = ndimage.label(binary_mask, structure=CONNECTIVITY_3D)
    return labelled, int(count)


def _component_stats(labelled: np.ndarray, count: int) -> tuple[int, int]:
    """Number of components and size of the largest one.

    Uses ``bincount`` rather than a per-label loop: for fragmented tumours the
    number of components can be large, and a python loop over labels is the
    difference between milliseconds and seconds.
    """
    if count == 0:
        return 0, 0
    sizes = np.bincount(labelled.ravel())[1:]  # drop background
    return int(count), int(sizes.max()) if sizes.size else 0


def calITHscore_3d(
    label_map: np.ndarray,
    min_area: int = 200,
    thresh: int = 1,
) -> float:
    """Compute the 3D intra-tumour heterogeneity score.

    Args:
        label_map: Voxel cluster labels, 0 = background, 1..K = clusters.
        min_area: Below this tumour volume, components of at most ``thresh``
            voxels are treated as noise and not counted.
        thresh: Noise threshold used when the tumour is small.

    Returns:
        ITH score in [0, 1]. Higher means more heterogeneous.
    """
    label_map = np.asarray(label_map)
    if label_map.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {label_map.shape}.")

    labels = np.unique(label_map)
    labels = labels[labels > 0]
    if labels.size == 0:
        raise ValueError("Label map has no foreground clusters (all zeros).")

    size = int(np.count_nonzero(label_map > 0))
    if size == 0:
        raise ValueError("Label map has no foreground voxels.")

    small_tumour = size <= min_area
    noise_cutoff = thresh if small_tumour else 1

    num_regions_list: list[int] = []
    max_area_list: list[int] = []

    for value in labels:
        binary = label_map == value
        labelled, count = label_components(binary)
        if count == 0:
            continue

        sizes = np.bincount(labelled.ravel())[1:]

        # Drop components at or below the noise cutoff.
        keep = sizes > noise_cutoff
        count = int(keep.sum())
        if count == 0:
            # Every component was noise; this cluster contributes nothing.
            continue

        num_regions_list.append(count)
        max_area_list.append(int(sizes[keep].max()))

    if not num_regions_list:
        # A perfectly homogeneous tumour: one cluster, one component.
        return 0.0

    score = 0.0
    for max_area, num_regions in zip(max_area_list, num_regions_list):
        score += float(max_area) / float(num_regions)

    score = score / size
    score = 1.0 - score

    # Floating point rounding can push this marginally outside [0, 1].
    return float(min(max(score, 0.0), 1.0))
