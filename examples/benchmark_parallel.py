"""Benchmark the effect of multiprocessing on feature extraction.

This reproduces the numbers quoted in the README. It uses a synthetic phantom,
so it can run anywhere.

Run:
    python examples/benchmark_parallel.py
"""

import logging
import time

from ith3d.features import extract_voxelwise_features
from ith3d.phantom import make_sphere_volume
from ith3d.roi import locate_tumor_3d

logging.basicConfig(level=logging.INFO, format="%(message)s")


def time_extraction(sub_img, sub_mask, n_voxels, *, parallel, workers=None):
    t0 = time.perf_counter()
    extract_voxelwise_features(sub_img, sub_mask, radius=2, parallel=parallel, workers=workers)
    dt = time.perf_counter() - t0
    return dt, n_voxels / dt


def main() -> None:
    image, mask, _ = make_sphere_volume(size=40, n_regions=4, noise=10.0, seed=0)
    sub_img, sub_mask, _ = locate_tumor_3d(image, mask, padding=2)
    n_voxels = int(sub_mask.sum())

    print(f"phantom: {sub_img.shape} crop, {n_voxels} tumour voxels, 5x5x5 windows\n")
    print(f"{'mode':<24}{'time (s)':>10}{'voxels/s':>12}{'speedup':>10}")
    print("-" * 56)

    baseline = None
    configs = [
        ("serial", dict(parallel=False)),
        ("4 processes", dict(parallel=True, workers=4)),
        ("8 processes", dict(parallel=True, workers=8)),
    ]
    for label, kwargs in configs:
        dt, rate = time_extraction(sub_img, sub_mask, n_voxels, **kwargs)
        if baseline is None:
            baseline = dt
            speedup = "1.00x"
        else:
            speedup = f"{baseline / dt:.2f}x"
        print(f"{label:<24}{dt:>10.2f}{rate:>12.1f}{speedup:>10}")

    print(
        "\nNote: speedup is sublinear because each worker pickles the cropped\n"
        "volume once at start-up, and pyradiomics itself is single-threaded."
    )


if __name__ == "__main__":
    main()
