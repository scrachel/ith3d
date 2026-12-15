"""Tests for voxel clustering."""

import numpy as np
import pytest

from ith3d.clustering import _stack_features, cluster_voxels, select_n_clusters


def _toy_mask():
    mask = np.zeros((8, 8, 8), np.uint8)
    mask[1:5, 1:5, 1:5] = 1
    return mask


def test_stack_features_concatenates_dict_blocks():
    feats = {"firstorder": np.ones((4, 2)), "glcm": np.zeros((4, 3))}
    stacked = _stack_features(feats)
    assert stacked.shape == (4, 5)


def test_stack_features_accepts_plain_array():
    arr = np.arange(20, dtype=float).reshape(5, 4)
    assert _stack_features(arr).shape == (5, 4)


def test_cluster_labels_are_one_based_and_shaped_like_mask():
    mask = _toy_mask()
    n = int(mask.sum())
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n, 6))

    label_map = cluster_voxels(mask, feats, cluster=3, fast=False, random_state=0)

    assert label_map.shape == mask.shape
    # Background stays 0, clusters are 1..K.
    assert (label_map[mask == 0] == 0).all()
    present = set(np.unique(label_map).tolist()) - {0}
    assert present == {1, 2, 3}


def test_cluster_count_must_be_positive():
    mask = _toy_mask()
    feats = np.random.default_rng(0).normal(size=(int(mask.sum()), 4))
    with pytest.raises(ValueError, match="cluster must be >= 2"):
        cluster_voxels(mask, feats, cluster=1)


def test_cluster_count_cannot_exceed_voxels():
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[0, 0, 0] = 1
    feats = np.zeros((1, 3))
    with pytest.raises(ValueError, match="not valid"):
        cluster_voxels(mask, feats, cluster=5)


def test_empty_mask_raises():
    mask = np.zeros((5, 5, 5), np.uint8)
    with pytest.raises(ValueError, match="No feature rows"):
        cluster_voxels(mask, np.zeros((0, 3)), cluster=2)


def test_same_seed_is_reproducible():
    mask = _toy_mask()
    feats = np.random.default_rng(1).normal(size=(int(mask.sum()), 6))
    a = cluster_voxels(mask, feats, cluster=3, fast=False, random_state=7)
    b = cluster_voxels(mask, feats, cluster=3, fast=False, random_state=7)
    np.testing.assert_array_equal(a, b)


def test_fast_path_triggers_on_large_input_and_keeps_labels_valid():
    mask = np.zeros((30, 30, 30), np.uint8)
    mask[5:20, 5:20, 5:20] = 1
    n = int(mask.sum())
    feats = np.random.default_rng(0).normal(size=(n, 5))

    label_map = cluster_voxels(
        mask, feats, cluster=4, fast=True, max_train_voxels=500, random_state=0
    )
    present = set(np.unique(label_map).tolist()) - {0}
    assert present == {1, 2, 3, 4}
    assert (label_map[mask == 0] == 0).all()


def test_select_n_clusters_returns_candidate_from_range():
    mask = _toy_mask()
    # Three well-separated blobs of features -> K=3 should win.
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [50, 50], [0, 50]])
    idx = rng.integers(0, 3, size=int(mask.sum()))
    feats = centres[idx] + rng.normal(scale=0.5, size=(int(mask.sum()), 2))

    best_k, scores = select_n_clusters(feats, k_range=range(2, 6), random_state=0)
    assert best_k in {2, 3, 4, 5}
    assert len(scores) > 0
