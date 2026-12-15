"""Minimal end-to-end example on a synthetic phantom.

Run:
    python examples/quickstart.py

No patient data is required: the phantom is generated in memory.
"""

import logging
import os
import time

import numpy as np

from ith3d.phantom import make_sphere_volume
from ith3d.pipeline import compute_ith3d
from ith3d.roi import reconstruct_label_map
from ith3d.scoring import calITHscore_3d

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    # A 48^3 volume with a 4-shell spherical "tumour".
    image, mask, true_region = make_sphere_volume(
        size=48, n_regions=4, noise=12.0, seed=0
    )
    print(f"volume {image.shape}, tumour voxels {int(mask.sum())}")

    # --- 1. Score a single case -------------------------------------------------
    t0 = time.perf_counter()
    result = compute_ith3d(
        image,
        mask,
        cluster=4,
        radius=2,
        parallel=False,
        random_state=0,
        keep_label_map=True,
    )
    dt = time.perf_counter() - t0

    print(f"\nITH score     : {result.ith_score:.6f}")
    print(f"clusters (K)  : {result.n_clusters}")
    print(f"tumour voxels : {result.n_voxels}")
    print(f"elapsed       : {dt:.1f}s")

    # --- 2. Put the label map back into full volume space ----------------------
    full = reconstruct_label_map(mask, result.label_map, result.target_point)
    print(f"label map     : {full.shape}, labels {sorted(set(np.unique(full)) - {0})}")

    # Every labelled voxel must lie inside the tumour, and every tumour voxel
    # must be labelled -- this is the invariant the test suite checks.
    assert (full[mask == 0] == 0).all(), "labels outside the tumour mask"
    assert (full[mask > 0] > 0).all(), "unlabelled tumour voxels"
    print("invariants    : OK")

    # --- 3. Compare against an intentionally homogeneous labelling --------------
    # A single-cluster map has no fragmentation, so the score must be 0.
    homogeneous = np.zeros_like(full)
    homogeneous[mask > 0] = 1
    print(f"\nscore (K=1)   : {calITHscore_3d(homogeneous):.6f}  (expected 0.0)")
    print(f"score (K={result.n_clusters})   : {result.ith_score:.6f}")


if __name__ == "__main__":
    main()
