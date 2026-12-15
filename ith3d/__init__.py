"""ITH3D: 3D voxel-wise intra-tumor heterogeneity quantification.

This package extends the 2D ITHscore approach to full 3D volumetric analysis.
It is a derivative work of ITHscore (MIT, Copyright (c) 2021 Jackie / Jiaqi Li,
Tsinghua University).
"""

__version__ = "0.1.0"

from .features import extract_voxelwise_features, ITHFeatureExtractor
from .clustering import cluster_voxels, select_n_clusters
from .scoring import calITHscore_3d, label_components
from .io import load_image, load_seg, save_label_map
from .roi import locate_tumor_3d, reconstruct_label_map, matrix_copy_to_point
from .pipeline import compute_ith3d, ITH3DResult

__all__ = [
    "__version__",
    "extract_voxelwise_features",
    "ITHFeatureExtractor",
    "cluster_voxels",
    "select_n_clusters",
    "calITHscore_3d",
    "label_components",
    "load_image",
    "load_seg",
    "save_label_map",
    "locate_tumor_3d",
    "reconstruct_label_map",
    "matrix_copy_to_point",
    "compute_ith3d",
    "ITH3DResult",
]
