"""End-to-end pipeline: image + mask -> ITH score (+ optional label map)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .clustering import cluster_voxels, select_n_clusters
from .features import DEFAULT_FEATURE_CLASSES, extract_voxelwise_features
from .io import load_image, load_seg, save_label_map, validate_shapes
from .roi import locate_tumor_3d, reconstruct_label_map
from .scoring import calITHscore_3d

logger = logging.getLogger(__name__)


@dataclass
class ITH3DResult:
    """Result of a 3D ITH computation."""

    ith_score: float
    n_voxels: int
    n_clusters: int
    label_map: np.ndarray | None = None
    target_point: tuple[int, int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def compute_ith3d(
    image: np.ndarray | str | Path,
    seg: np.ndarray | str | Path,
    cluster: int | None = None,
    radius: int = 2,
    padding: int = 2,
    parallel: bool = True,
    workers: int | None = None,
    fast: bool = True,
    random_state: int = 0,
    auto_cluster: bool = False,
    k_range: range = range(3, 10),
    feature_classes=DEFAULT_FEATURE_CLASSES,
    min_area: int = 200,
    keep_label_map: bool = False,
) -> ITH3DResult:
    """Quantify intra-tumour heterogeneity from a full 3D volume.

    Args:
        image: 3D array, or path to a NIfTI/DICOM series.
        seg: 3D mask, or path to a NIfTI/.dcm mask.
        cluster: Number of sub-regions. Required unless ``auto_cluster`` is set.
        radius: Neighbourhood half-width for per-voxel features.
        padding: Margin around the tumour bounding box.
        parallel: Use a process pool for feature extraction.
        workers: Process count (default: min(cpu, 8)).
        fast: Subsample-then-predict path when there are many voxels.
        random_state: Seed for subsampling, K-Means and auto-K selection.
        auto_cluster: Select K by silhouette score.
        k_range: Candidate K values when ``auto_cluster`` is True.
        feature_classes: pyradiomics feature classes.
        min_area: Small-tumour threshold passed to the scorer.
        keep_label_map: Attach the cropped label map to the result.

    Returns:
        :class:`ITH3DResult`. When ``keep_label_map`` is set, the label map is
        cropped to the bounding box; use :attr:`ITH3DResult.target_point` with
        :func:`ith3d.roi.reconstruct_label_map` to place it in full volume space.
    """
    if isinstance(image, (str, Path)):
        image = load_image(image)
    if isinstance(seg, (str, Path)):
        seg = load_seg(seg)

    image = np.asarray(image)
    seg = np.asarray(seg)
    validate_shapes(image, seg)

    if not auto_cluster and cluster is None:
        raise ValueError("Provide `cluster`, or set auto_cluster=True.")

    sub_img, sub_mask, target_point = locate_tumor_3d(image, seg, padding=padding)
    n_voxels = int(np.count_nonzero(sub_mask > 0))
    if n_voxels == 0:
        raise ValueError("Segmentation contains no tumour voxels.")

    features = extract_voxelwise_features(
        sub_img,
        sub_mask,
        radius=radius,
        workers=workers,
        parallel=parallel,
        feature_classes=feature_classes,
    )

    if auto_cluster:
        cluster, _ = select_n_clusters(features, k_range=k_range, random_state=random_state)
        logger.info("Auto-selected K=%d", cluster)
    assert cluster is not None

    label_map = cluster_voxels(
        sub_mask,
        features,
        cluster=cluster,
        fast=fast,
        random_state=random_state,
    )
    score = calITHscore_3d(label_map, min_area=min_area)

    return ITH3DResult(
        ith_score=score,
        n_voxels=n_voxels,
        n_clusters=int(cluster),
        label_map=label_map if keep_label_map else None,
        target_point=target_point,
    )


def batch_compute(
    data_dir: str | Path,
    roi_dir: str | Path,
    pattern: str = "{pid}_ct.nii.gz",
    roi_pattern: str = "{pid}_ct_seg.nii.gz",
    out_csv: str | Path | None = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """Run the pipeline over a directory of cases.

    Files are matched by patient id: a case is processed when both the image and
    its mask exist. Failures are recorded with an ``error`` field rather than
    aborting the whole batch.

    Returns:
        One dict per case with keys ``id``, ``ith_score``, ``n_clusters``,
        ``n_voxels`` (or ``error``).
    """
    import csv

    data_dir = Path(data_dir)
    roi_dir = Path(roi_dir)
    if not data_dir.is_dir():
        raise NotADirectoryError(f"{data_dir} is not a directory.")

    rows: list[dict[str, Any]] = []
    for roi_file in sorted(roi_dir.glob(roi_pattern.replace("{pid}", "*"))):
        pid = roi_file.name.split("_")[0]
        img_file = data_dir / pattern.format(pid=pid)
        if not img_file.is_file():
            logger.warning("No image for patient %s (looked for %s)", pid, img_file.name)
            continue

        try:
            result = compute_ith3d(img_file, roi_file, **kwargs)
            rows.append(
                {
                    "id": pid,
                    "ith_score": result.ith_score,
                    "n_clusters": result.n_clusters,
                    "n_voxels": result.n_voxels,
                }
            )
        except Exception as exc:  # keep the batch alive
            logger.exception("Failed on patient %s", pid)
            rows.append({"id": pid, "error": f"{type(exc).__name__}: {exc}"})

    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["id", "ith_score", "n_clusters", "n_voxels", "error"]
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    return rows
