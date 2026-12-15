"""End-to-end pipeline tests on the synthetic phantom."""

import numpy as np
import pytest

from ith3d.io import validate_shapes
from ith3d.pipeline import compute_ith3d
from ith3d.phantom import make_sphere_volume
from ith3d.roi import locate_tumor_3d, reconstruct_label_map


def test_pipeline_produces_score_in_range(small_phantom):
    img, mask, _ = small_phantom
    result = compute_ith3d(
        img, mask, cluster=4, radius=1, parallel=False, random_state=0
    )
    assert 0.0 <= result.ith_score <= 1.0
    assert result.n_clusters == 4
    assert result.n_voxels > 0


def test_pipeline_is_reproducible(small_phantom):
    img, mask, _ = small_phantom
    a = compute_ith3d(img, mask, cluster=3, radius=1, parallel=False, random_state=0)
    b = compute_ith3d(img, mask, cluster=3, radius=1, parallel=False, random_state=0)
    assert a.ith_score == pytest.approx(b.ith_score)


def test_label_map_round_trips_into_full_volume(small_phantom):
    img, mask, _ = small_phantom
    result = compute_ith3d(
        img, mask, cluster=3, radius=1, parallel=False, keep_label_map=True,
        random_state=0,
    )
    assert result.label_map is not None

    full = reconstruct_label_map(mask, result.label_map, result.target_point)
    assert full.shape == mask.shape
    # Every labelled voxel must fall inside the tumour mask.
    assert (full[mask == 0] == 0).all()
    # And no tumour voxel may be left unlabelled.
    assert (full[mask > 0] > 0).all()


def test_requires_cluster_or_auto(small_phantom):
    img, mask, _ = small_phantom
    with pytest.raises(ValueError, match="Provide `cluster`"):
        compute_ith3d(img, mask, radius=1, parallel=False)


def test_auto_cluster_selects_valid_k(small_phantom):
    img, mask, _ = small_phantom
    result = compute_ith3d(
        img, mask, auto_cluster=True, k_range=range(2, 5), radius=1,
        parallel=False, random_state=0,
    )
    assert 2 <= result.n_clusters <= 4


def test_shape_mismatch_raises():
    img = np.zeros((10, 10, 10))
    seg = np.zeros((10, 10, 11), np.uint8)
    with pytest.raises(ValueError, match="does not match"):
        compute_ith3d(img, seg, cluster=2, parallel=False)


def test_empty_segmentation_raises():
    img = np.zeros((10, 10, 10))
    seg = np.zeros((10, 10, 10), np.uint8)
    with pytest.raises(ValueError, match="[Ee]mpty"):
        compute_ith3d(img, seg, cluster=2, parallel=False)


def test_validate_shapes_helper():
    validate_shapes(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))
    with pytest.raises(ValueError):
        validate_shapes(np.zeros((4, 4, 4)), np.zeros((4, 4, 5)))


def test_more_shells_do_not_crash_and_stay_bounded():
    """A 5-shell phantom exercises more distinct feature values per voxel."""
    img, mask, _ = make_sphere_volume(size=24, n_regions=5, noise=12.0, seed=3)
    result = compute_ith3d(img, mask, cluster=5, radius=1, parallel=False, random_state=0)
    assert 0.0 <= result.ith_score <= 1.0
