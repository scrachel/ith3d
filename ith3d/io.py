"""Image and segmentation I/O.

Original 2D loading logic: ITHscore (MIT, (c) 2021 Jackie).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def read_dcm_series(dcm_dir: str | os.PathLike) -> sitk.Image:
    """Read a DICOM series directory into a SimpleITK image.

    Slices are ordered by the geometry of the series (GDCM ordering), so the
    result is independent of file name order on disk.
    """
    reader = sitk.ImageSeriesReader()
    series_files = reader.GetGDCMSeriesFileNames(str(dcm_dir))
    if not series_files:
        raise ValueError(f"No DICOM series found in {dcm_dir!r}")
    reader.SetFileNames(series_files)
    return reader.Execute()


def load_image(path: str | os.PathLike) -> np.ndarray:
    """Load a CT volume as a 3D numpy array.

    Args:
        path: NIfTI file (.nii/.nii.gz) or a DICOM series directory.

    Returns:
        3D array with shape (z, y, x).
    """
    path = Path(path)
    if path.is_dir():
        image = read_dcm_series(path)
    else:
        image = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(image)


def load_seg(path: str | os.PathLike) -> np.ndarray:
    """Load a segmentation mask as a 3D numpy array.

    Supports .nii/.nii.gz and a single-file DICOM mask (.dcm), which SimpleITK
    sometimes fails to read for RTSTRUCT exports.
    """
    path = Path(path)
    if path.suffix.lower() == ".dcm":
        import pydicom

        ds = pydicom.read_file(str(path))
        return ds.pixel_array
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def validate_shapes(image: np.ndarray, seg: np.ndarray) -> None:
    """Raise if image and mask geometry disagree."""
    if image.shape != seg.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match mask shape {seg.shape}. "
            "Resample the mask onto the image grid first."
        )


def save_label_map(
    label_map: np.ndarray,
    reference_path: str | os.PathLike,
    out_path: str | os.PathLike,
) -> None:
    """Write a label map to disk, copying spacing/origin/direction from a reference.

    Keeping the reference geometry is what makes the output usable downstream:
    a label volume without correct spacing cannot be overlaid on the CT.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    as_uint = np.asarray(label_map).astype(np.uint16, copy=False)
    img = sitk.GetImageFromArray(as_uint)
    reference_path = Path(reference_path)
    if reference_path.suffix.lower() == ".dcm":
        reference = sitk.ReadImage(str(reference_path))
    else:
        reference = sitk.ReadImage(str(reference_path))
    try:
        img.CopyInformation(reference)
    except RuntimeError as exc:  # geometry mismatch
        raise ValueError(
            f"Cannot copy geometry from {reference_path} onto label map: {exc}"
        ) from exc
    sitk.WriteImage(img, str(out_path))
