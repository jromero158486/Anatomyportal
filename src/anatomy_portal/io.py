"""NIfTI loading with an independent SimpleITK cross-check of the header geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from anatomy_portal.geometry import FloatArray


@dataclass(frozen=True)
class SitkGeometry:
    size_xyz: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin_lps: tuple[float, float, float]
    direction_lps: FloatArray

    def affine_ras(self) -> FloatArray:
        """Rebuild the RAS+ voxel-to-world affine from ITK's LPS geometry."""
        lps = np.eye(4)
        lps[:3, :3] = self.direction_lps * np.asarray(self.spacing)[None, :]
        lps[:3, 3] = self.origin_lps
        return np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps


def load_nifti(path: Path) -> nib.Nifti1Image:
    img = nib.load(str(path))
    if not isinstance(img, nib.Nifti1Image | nib.Nifti2Image):
        raise ValueError(f"{path} is not a NIfTI image")
    return img


def read_sitk_geometry(path: Path) -> SitkGeometry:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    dim = reader.GetDimension()
    if dim != 3:
        raise ValueError(f"expected a 3D image, got {dim}D")
    size = tuple(int(v) for v in reader.GetSize())
    spacing = tuple(float(v) for v in reader.GetSpacing())
    origin = tuple(float(v) for v in reader.GetOrigin())
    direction = np.asarray(reader.GetDirection(), dtype=np.float64).reshape(3, 3)
    return SitkGeometry(
        size_xyz=(size[0], size[1], size[2]),
        spacing=(spacing[0], spacing[1], spacing[2]),
        origin_lps=(origin[0], origin[1], origin[2]),
        direction_lps=direction,
    )
