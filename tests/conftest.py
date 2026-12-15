"""Shared fixtures. Tests use synthetic phantoms only: no patient data."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

# Make the package importable without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# pyradiomics logs per-voxel; keep test output readable.
for name in list(logging.root.manager.loggerDict):
    if "radiomics" in name:
        logging.getLogger(name).setLevel(logging.CRITICAL)


@pytest.fixture(scope="session")
def small_phantom():
    """32^3 sphere with 3 intensity shells."""
    from ith3d.phantom import make_sphere_volume

    return make_sphere_volume(size=32, n_regions=3, noise=8.0, seed=0)


@pytest.fixture(scope="session")
def tiny_phantom():
    """16^3 sphere, small enough for fast feature-extraction tests."""
    from ith3d.phantom import make_sphere_volume

    return make_sphere_volume(size=16, n_regions=3, noise=5.0, seed=0)
