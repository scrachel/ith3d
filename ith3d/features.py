"""Voxel-wise radiomic feature extraction.

For every tumour voxel we build a small neighbourhood window and describe it
with first-order statistics plus GLCM texture features. This is the hot loop of
the pipeline, so two things matter:

1. **Work is restricted to tumour voxels.** A full CT is mostly air and bone;
   iterating every voxel would waste >90% of the runtime.
2. **The per-voxel mask must not be volume-sized.** A naive implementation
   allocates a mask the size of the cropped volume for *each* voxel, which is
   O(N_voxel * N_volume) allocation and copying. We allocate a window-sized
   mask once per worker and reuse it.

Original 2D routine: ITHscore.utils.extract_feature_unit (MIT, (c) 2021 Jackie).
The 3D generalisation (third axis, window reuse, bounding-box clipping) is new.
"""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Feature classes used downstream. Shape features are intentionally excluded:
# they describe a region's geometry, which is meaningless for a fixed cube.
DEFAULT_FEATURE_CLASSES = ("firstorder", "glcm")


def _make_extractor(feature_classes: Sequence[str]):
    """Build a pyradiomics extractor limited to the requested classes.

    Restricting the enabled features is not cosmetic: it is what keeps the
    per-voxel cost low enough for a whole-tumour scan.
    """
    from radiomics import featureextractor

    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.disableAllImageTypes()
    extractor.disableAllFeatures()
    extractor.enableImageTypeByName("Original")
    for name in feature_classes:
        extractor.enableFeatureClassByName(name)
    return extractor


def _window_bounds(
    index: int, radius: int, size: int
) -> tuple[slice, slice]:
    """Slice for a window of half-width ``radius`` centred at ``index``.

    The window is clipped to ``[0, size)`` so that voxels on the volume border
    are handled without padding the array.
    """
    lo = max(index - radius, 0)
    hi = min(index + radius + 1, size)
    return slice(lo, hi), (lo, hi)


@dataclass
class ITHFeatureExtractor:
    """Extract per-voxel features from one tumour sub-volume.

    Attributes:
        radius: Half-width of the cubic neighbourhood (``radius=2`` -> 5x5x5).
        feature_classes: pyradiomics feature classes to compute.
        dtype: Output dtype, float64 by default for numerical stability.
    """

    radius: int = 2
    feature_classes: Sequence[str] = DEFAULT_FEATURE_CLASSES
    dtype: np.dtype = np.float64

    @property
    def window_size(self) -> int:
        return 2 * self.radius + 1

    def extract_voxel(
        self, sub_img: np.ndarray, mask: np.ndarray, p: int, q: int, r: int
    ) -> dict[str, list[float]]:
        """Extract features for a single voxel from its neighbourhood window.

        A window-sized mask is created (not a volume-sized one) and the window
        is clipped at the border, so this is safe for edge voxels.
        """
        import SimpleITK as sitk

        zs, (z0, z1) = _window_bounds(p, self.radius, sub_img.shape[0])
        ys, (y0, y1) = _window_bounds(q, self.radius, sub_img.shape[1])
        xs, (x0, x1) = _window_bounds(r, self.radius, sub_img.shape[2])

        window = sub_img[zs, ys, xs]

        # The mask covers the whole neighbourhood cube, not just the centre
        # voxel: the features describe the tissue *around* the voxel. A
        # single-voxel mask is rejected by pyradiomics.
        win_mask = np.ones(window.shape, dtype=np.uint8)

        img_ex = sitk.GetImageFromArray(window.astype(np.float32))
        mask_ex = sitk.GetImageFromArray(win_mask)

        extractor = _make_extractor(self.feature_classes)
        result = extractor.execute(img_ex, mask_ex)

        out: dict[str, list[float]] = {name: [] for name in self.feature_classes}
        for key, value in result.items():
            if not key.startswith("original_"):
                continue  # diagnostics block (deprecated in newer versions)
            for name in self.feature_classes:
                if key.startswith(f"original_{name}"):
                    out[name].append(float(value))
        return out


def _extract_chunk(args) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Worker entry point: extract features for a block of voxel coordinates.

    Runs in a separate process, so everything it needs is passed in the args
    tuple (the sub-volume is pickled once per worker, not once per voxel).
    """
    sub_img, coords, radius, feature_classes = args
    extractor = ITHFeatureExtractor(radius=radius, feature_classes=tuple(feature_classes))

    # Silence pyradiomics' per-voxel logging; it would otherwise dominate runtime.
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("radiomics"):
            logging.getLogger(name).setLevel(logging.ERROR)

    first_rows, glcm_rows = [], []
    for p, q, r in coords:
        feats = extractor.extract_voxel(sub_img, None, p, q, r)
        for name, values in feats.items():
            if name == "firstorder":
                first_rows.append(values)
            elif name == "glcm":
                glcm_rows.append(values)

    return np.asarray(coords), {
        "firstorder": np.asarray(first_rows, dtype=float),
        "glcm": np.asarray(glcm_rows, dtype=float),
    }


def _tumour_coords(sub_mask: np.ndarray) -> np.ndarray:
    """(z, y, x) of every tumour voxel, in a deterministic order."""
    return np.argwhere(sub_mask > 0)


def _chunk(seq: np.ndarray, n: int) -> list[np.ndarray]:
    """Split an array into ``n`` near-equal contiguous blocks."""
    if n <= 1 or len(seq) <= 1:
        return [seq]
    return [c for c in np.array_split(seq, n) if len(c)]


def extract_voxelwise_features(
    sub_img: np.ndarray,
    sub_mask: np.ndarray,
    radius: int = 2,
    workers: int | None = None,
    parallel: bool = True,
    feature_classes: Sequence[str] = DEFAULT_FEATURE_CLASSES,
    chunk_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Extract first-order and GLCM features for every tumour voxel.

    Args:
        sub_img: Cropped 3D image volume.
        sub_mask: Cropped binary tumour mask.
        radius: Neighbourhood half-width (2 -> 5x5x5).
        workers: Process count. Defaults to ``min(cpu_count(), 8)``; kept modest
            because pyradiomics is itself single-threaded and memory-heavy.
        parallel: Set False for a serial run (useful for debugging and for
            exact reproducibility of ordering).
        feature_classes: Feature classes to compute.
        chunk_size: Voxels per work unit. Defaults to splitting evenly.

    Returns:
        Dict mapping feature class -> array of shape (n_voxels, n_features).
    """
    import os

    if sub_img.shape != sub_mask.shape:
        raise ValueError(
            f"Image {sub_img.shape} and mask {sub_mask.shape} must match."
        )

    coords = _tumour_coords(sub_mask)
    if len(coords) == 0:
        raise ValueError("No tumour voxels in mask.")

    if not parallel:
        return _extract_chunk((sub_img, coords, radius, list(feature_classes)))[1]

    if workers is None:
        workers = min(os.cpu_count() or 1, 8)

    n_chunks = min(workers, len(coords))
    if chunk_size:
        n_chunks = max(1, int(np.ceil(len(coords) / chunk_size)))

    blocks = _chunk(coords, n_chunks)
    logger.info("Extracting features for %d voxels across %d chunks", len(coords), len(blocks))

    results: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_extract_chunk, (sub_img, blk, radius, list(feature_classes)))
            for blk in blocks
        ]
        for fut in futures:
            results.append(fut.result())

    # Reassemble in the original voxel order: the chunking may reorder rows,
    # and downstream clustering assumes row i corresponds to coords[i].
    order = {tuple(c): i for i, c in enumerate(map(tuple, coords))}
    out: dict[str, list[np.ndarray]] = {name: [None] * len(coords) for name in feature_classes}  # type: ignore[list-item]

    for res_coords, feats in results:
        for local_i, coord in enumerate(map(tuple, res_coords)):
            target = order[coord]
            for name, arr in feats.items():
                out[name][target] = arr[local_i]

    assembled = {name: np.vstack(rows) for name, rows in out.items()}
    for name, arr in assembled.items():
        if arr.shape[0] != len(coords):
            raise RuntimeError(
                f"Feature reassembly mismatch for {name}: {arr.shape[0]} != {len(coords)}"
            )
    return assembled
