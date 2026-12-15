"""Tests for the 3D ITH scoring logic."""

import numpy as np
import pytest

from ith3d.scoring import CONNECTIVITY_3D, calITHscore_3d, label_components


def test_connectivity_is_18_neighbourhood():
    """The structure matches the original (2, 2) call, which is 18-connectivity.

    ``generate_binary_structure(3, 2)`` keeps face- and edge-sharing voxels
    (18 neighbourhoods + centre = 19 entries). It is *not* 26-connectivity.
    """
    assert CONNECTIVITY_3D.sum() == 19


def test_label_components_joins_edge_adjacent_voxels():
    mask = np.zeros((5, 5, 5), bool)
    mask[1, 1, 1] = True
    mask[2, 2, 1] = True  # edge-adjacent -> connected under 18-connectivity
    _, count = label_components(mask)
    assert count == 1


def test_label_components_separates_corner_adjacent_voxels():
    """Corner-only contact is not linked under 18-connectivity."""
    mask = np.zeros((5, 5, 5), bool)
    mask[1, 1, 1] = True
    mask[2, 2, 2] = True
    _, count = label_components(mask)
    assert count == 2


def test_label_components_separates_distant_blobs():
    mask = np.zeros((9, 9, 9), bool)
    mask[0:2, 0:2, 0:2] = True
    mask[6:8, 6:8, 6:8] = True
    _, count = label_components(mask)
    assert count == 2


def test_single_connected_cluster_scores_zero():
    """A homogeneous tumour (one blob, one cluster) has no heterogeneity."""
    labels = np.zeros((9, 9, 9), np.uint16)
    labels[2:7, 2:7, 2:7] = 1
    assert calITHscore_3d(labels) == pytest.approx(0.0)


def test_fragmented_clusters_score_positive():
    labels = np.zeros((9, 9, 9), np.uint16)
    labels[0:3, 0:3, 0:3] = 1
    labels[6:9, 6:9, 6:9] = 1  # cluster 1 in two pieces
    labels[0:3, 6:9, 0:3] = 2
    score = calITHscore_3d(labels)
    assert score > 0.0
    assert score == pytest.approx(0.5)


def test_score_is_bounded():
    rng = np.random.default_rng(0)
    labels = rng.integers(1, 5, size=(12, 12, 12)).astype(np.uint16)
    score = calITHscore_3d(labels)
    assert 0.0 <= score <= 1.0


def test_more_fragmentation_scores_higher():
    """Splitting a cluster into more pieces must increase the score."""
    coarse = np.zeros((12, 12, 12), np.uint16)
    coarse[1:4, 1:4, 1:4] = 1
    coarse[8:11, 8:11, 8:11] = 1

    fine = np.zeros((12, 12, 12), np.uint16)
    for a in range(1, 11, 3):
        for b in range(1, 11, 3):
            fine[a : a + 2, b : b + 2, 0:2] = 1

    assert calITHscore_3d(fine) > calITHscore_3d(coarse)


def test_all_background_raises():
    with pytest.raises(ValueError, match="no foreground"):
        calITHscore_3d(np.zeros((5, 5, 5), np.uint16))


def test_non_3d_input_raises():
    with pytest.raises(ValueError, match="3D label map"):
        calITHscore_3d(np.zeros((5, 5), np.uint16))


def test_works_when_labels_are_not_contiguous():
    """Clusters labelled 1 and 5 (not 1,2,3) must still be handled.

    Each cluster here is a single connected blob, so the score is exactly 0 --
    the point of this test is that sparse label values do not break indexing.
    """
    labels = np.zeros((9, 9, 9), np.uint16)
    labels[0:3, 0:3, 0:3] = 1
    labels[6:9, 6:9, 6:9] = 5
    score = calITHscore_3d(labels)
    assert score == pytest.approx(0.0)


def test_sparse_labels_still_detect_fragmentation():
    """Fragmentation is measured per label value even when labels are sparse."""
    labels = np.zeros((9, 9, 9), np.uint16)
    labels[0:3, 0:3, 0:3] = 5
    labels[6:9, 6:9, 6:9] = 5  # label 5 appears in two pieces
    # Two equal components of 27 voxels out of 54 total:
    # score = 1 - (max_area / n_components) / volume = 1 - (27/2)/54 = 0.75
    assert calITHscore_3d(labels) == pytest.approx(0.75)


def test_small_tumour_noise_threshold_branch():
    """With min_area above the tumour size, components <= thresh are dropped."""
    labels = np.zeros((7, 7, 7), np.uint16)
    labels[1, 1, 1] = 1  # single-voxel component
    labels[5, 5, 5] = 1  # another single-voxel component
    # Every component is noise here, so the score degenerates to 0.
    assert calITHscore_3d(labels, min_area=1000, thresh=1) == pytest.approx(0.0)
