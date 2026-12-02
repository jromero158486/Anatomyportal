"""Voxel-to-world geometry helpers (NIfTI RAS+ convention)."""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Geometry:
    shape: tuple[int, ...]
    spacing: tuple[float, float, float]
    affine: FloatArray
    axcodes: tuple[str, str, str]

    @property
    def voxel_volume_mm3(self) -> float:
        sx, sy, sz = self.spacing
        return sx * sy * sz

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "spacing_mm": [round(s, 6) for s in self.spacing],
            "affine": np.round(self.affine, 6).tolist(),
            "axcodes": "".join(self.axcodes),
            "voxel_volume_mm3": round(self.voxel_volume_mm3, 6),
        }


def spacing_from_affine(affine: FloatArray) -> tuple[float, float, float]:
    s = np.linalg.norm(affine[:3, :3], axis=0)
    return float(s[0]), float(s[1]), float(s[2])


def axcodes_from_affine(affine: FloatArray) -> tuple[str, str, str]:
    codes = nib.aff2axcodes(affine)
    return str(codes[0]), str(codes[1]), str(codes[2])


def shear_degrees(affine: FloatArray) -> float:
    """Largest deviation from 90 degrees between voxel axes (0 for an orthogonal grid)."""
    cols = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    worst = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            cos = float(np.clip(abs(cols[:, i] @ cols[:, j]), 0.0, 1.0))
            worst = max(worst, abs(90.0 - float(np.degrees(np.arccos(cos)))))
    return worst


def obliquity_degrees(affine: FloatArray) -> float:
    """Largest angle between a voxel axis and its nearest world axis."""
    cols = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    cos = np.clip(np.abs(cols).max(axis=0), 0.0, 1.0)
    return float(np.degrees(np.arccos(cos)).max())


def geometry_of(img: nib.Nifti1Image) -> Geometry:
    affine = np.asarray(img.affine, dtype=np.float64)
    return Geometry(
        shape=tuple(int(n) for n in img.shape),
        spacing=spacing_from_affine(affine),
        affine=affine,
        axcodes=axcodes_from_affine(affine),
    )


def affines_close(a: FloatArray, b: FloatArray, *, atol_mm: float = 1e-3) -> bool:
    return bool(np.allclose(a, b, atol=atol_mm, rtol=0.0))


def ras_to_lps(affine: FloatArray) -> FloatArray:
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ affine
