"""Synthetic phantom generator for tests and demos.

Real CT data cannot be shipped with this repository (patient privacy), so the
tests and the quickstart use a deliberately simple phantom:

* a spherical "tumour" whose intensity is split into concentric or patchy
  regions, giving a known, controllable degree of heterogeneity;
* optional noise to make the texture statistics non-degenerate.

Because the geometry and the region assignment are known analytically, the
phantom doubles as an end-to-end correctness check.
"""

from __future__ import annotations

import numpy as np


def make_sphere_volume(
    size: int = 64,
    radius: float | None = None,
    n_regions: int = 1,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a spherical tumour phantom.

    Args:
        size: Edge length of the cubic volume.
        radius: Sphere radius in voxels (default: ``size / 4``).
        n_regions: Number of intensity shells, from centre outwards. More shells
            means a more heterogeneous texture.
        noise: Standard deviation of additive Gaussian noise.
        seed: RNG seed.

    Returns:
        ``(image, mask, true_region)`` where ``true_region`` labels each tumour
        voxel by shell (0 = background).
    """
    if size < 8:
        raise ValueError("size must be >= 8")
    if radius is None:
        radius = size / 4.0
    if n_regions < 1:
        raise ValueError("n_regions must be >= 1")

    rng = np.random.default_rng(seed)

    grid = np.indices((size, size, size), dtype=float)
    centre = (size - 1) / 2.0
    dist = np.sqrt(sum((g - centre) ** 2 for g in grid))

    mask = (dist <= radius).astype(np.uint8)

    # Assign shells: region index grows with distance from the centre.
    shell = np.zeros_like(dist)
    inner = 0.0
    for k in range(n_regions):
        outer = radius * (k + 1) / n_regions
        shell[(dist > inner) & (dist <= outer)] = k + 1
        inner = outer
    true_region = (shell * mask).astype(np.uint16)

    # Intensity per shell, spread out so texture features differ.
    image = np.full((size, size, size), -1000.0, dtype=float)  # air
    for k in range(1, n_regions + 1):
        image[true_region == k] = 40.0 + 80.0 * k
    if noise > 0:
        image = image + rng.normal(0.0, noise, size=image.shape)

    return image, mask, true_region
