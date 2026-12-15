"""Voxel clustering into tumour sub-regions (habitats).

Voxels are described by their neighbourhood radiomic features, normalised, then
grouped with K-Means. The cluster count can be fixed or selected by silhouette
score over a range of K.

Original 2D logic: ITHscore.pixel_clustering (MIT, (c) 2021 Jackie).
Additions here: labelled as a reusable function, subsample-then-predict path for
large voxel counts, and an explicit random_state for reproducibility.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler


def _stack_features(features: dict[str, np.ndarray] | np.ndarray) -> np.ndarray:
    """Concatenate feature blocks into a single (n_voxels, n_features) matrix."""
    if isinstance(features, dict):
        blocks = [np.asarray(features[k], dtype=float) for k in sorted(features)]
        if not blocks:
            raise ValueError("Feature dict is empty.")
        return np.hstack(blocks)
    arr = np.asarray(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def cluster_voxels(
    sub_mask: np.ndarray,
    features: dict[str, np.ndarray] | np.ndarray,
    cluster: int = 6,
    fast: bool = True,
    max_train_voxels: int = 5000,
    random_state: int = 0,
) -> np.ndarray:
    """Assign each tumour voxel to one of ``cluster`` sub-regions.

    Args:
        sub_mask: Cropped binary tumour mask.
        features: Feature matrix, or dict produced by
            :func:`ith3d.features.extract_voxelwise_features`.
        cluster: Number of clusters (K).
        fast: When True and the voxel count exceeds ``max_train_voxels``, fit
            K-Means on a random subsample and predict the rest. Exact K-Means on
            ~1e5 voxels is O(N*K*iters) and dominates runtime.
        max_train_voxels: Subsample size for the fast path.
        random_state: Seed for both the subsample and K-Means, so results are
            reproducible run to run.

    Returns:
        Integer label map, same shape as ``sub_mask``. Background is 0 and
        clusters are 1..K.
    """
    matrix = _stack_features(features)
    n_voxels = matrix.shape[0]
    if n_voxels == 0:
        raise ValueError("No feature rows: the mask has no tumour voxels.")

    if cluster < 2:
        raise ValueError("cluster must be >= 2.")
    if cluster >= n_voxels:
        raise ValueError(
            f"cluster={cluster} is not valid for {n_voxels} voxels."
        )

    scaler = MinMaxScaler()
    matrix = scaler.fit_transform(matrix)

    rng = np.random.default_rng(random_state)
    if fast and n_voxels > max_train_voxels:
        idx = rng.choice(n_voxels, size=max_train_voxels, replace=False)
        km = KMeans(n_clusters=cluster, n_init="auto", random_state=random_state)
        km.fit(matrix[idx])
        labels = km.predict(matrix)
    else:
        km = KMeans(n_clusters=cluster, n_init="auto", random_state=random_state)
        labels = km.fit_predict(matrix)

    label_map = np.zeros(sub_mask.shape, dtype=np.uint16)
    coords = np.argwhere(sub_mask > 0)
    if len(coords) != len(labels):
        raise RuntimeError(
            f"{len(coords)} tumour voxels but {len(labels)} cluster labels."
        )
    # Labels are 1-based so that 0 can mean background.
    label_map[tuple(coords.T)] = np.asarray(labels, dtype=np.uint16) + 1
    return label_map


def select_n_clusters(
    features: dict[str, np.ndarray] | np.ndarray,
    k_range: range = range(3, 10),
    random_state: int = 0,
) -> tuple[int, list[float]]:
    """Pick the cluster count maximising the silhouette score.

    Returns:
        ``(best_k, scores)`` where ``scores`` is aligned with ``k_range``.
    """
    matrix = MinMaxScaler().fit_transform(_stack_features(features))
    scores: list[float] = []
    ks: list[int] = []

    for k in k_range:
        if k >= matrix.shape[0]:
            continue
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        labels = km.fit_predict(matrix)
        # silhouette_score needs at least 2 distinct labels.
        if len(np.unique(labels)) < 2:
            continue
        scores.append(float(silhouette_score(matrix, labels, metric="euclidean")))
        ks.append(k)

    if not scores:
        raise ValueError(
            f"Could not evaluate any K in {list(k_range)} for {matrix.shape[0]} voxels."
        )
    best = ks[int(np.argmax(scores))]
    return best, scores
