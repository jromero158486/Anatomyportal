"""Synthetic abdominal CT phantom with analytically known organ volumes (tests and demos)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from anatomy_portal.geometry import FloatArray


@dataclass(frozen=True)
class Ellipsoid:
    name: str
    center_mm: tuple[float, float, float]
    radii_mm: tuple[float, float, float]
    hu: float

    @property
    def volume_ml(self) -> float:
        a, b, c = self.radii_mm
        return 4.0 / 3.0 * math.pi * a * b * c / 1000.0


BODY = Ellipsoid("body", (0.0, 0.0, 0.0), (150.0, 100.0, 140.0), 40.0)
ORGANS: tuple[Ellipsoid, ...] = (
    Ellipsoid("liver", (-55.0, 10.0, 40.0), (60.0, 45.0, 50.0), 60.0),
    Ellipsoid("spleen", (75.0, 30.0, 45.0), (25.0, 20.0, 35.0), 50.0),
    Ellipsoid("kidney_left", (60.0, 45.0, -10.0), (20.0, 18.0, 40.0), 30.0),
    Ellipsoid("kidney_right", (-60.0, 45.0, -20.0), (20.0, 18.0, 40.0), 30.0),
    Ellipsoid("vertebrae_L1", (0.0, 60.0, 0.0), (18.0, 18.0, 60.0), 700.0),
)


def ras_affine(
    spacing: tuple[float, float, float],
    shape: tuple[int, int, int],
    axcodes: str = "RAS",
) -> FloatArray:
    """Affine for a grid centred on the world origin with the requested axis orientation."""
    world = {
        "R": (0, 1.0),
        "L": (0, -1.0),
        "A": (1, 1.0),
        "P": (1, -1.0),
        "S": (2, 1.0),
        "I": (2, -1.0),
    }
    if sorted(world[c][0] for c in axcodes) != [0, 1, 2]:
        raise ValueError(f"invalid axcodes {axcodes!r}")
    aff = np.zeros((4, 4))
    aff[3, 3] = 1.0
    for vox_axis, code in enumerate(axcodes):
        w, sign = world[code]
        aff[w, vox_axis] = sign * spacing[vox_axis]
    centre = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    aff[:3, 3] = -aff[:3, :3] @ centre
    return aff


def world_coordinates(affine: FloatArray, shape: tuple[int, int, int]) -> FloatArray:
    idx = np.indices(shape, dtype=np.float64).reshape(3, -1)
    xyz = affine[:3, :3] @ idx + affine[:3, 3:4]
    return xyz.reshape((3, *shape))


def _inside(xyz: FloatArray, e: Ellipsoid) -> np.ndarray:
    c = np.asarray(e.center_mm)[:, None, None, None]
    r = np.asarray(e.radii_mm)[:, None, None, None]
    return np.asarray((((xyz - c) / r) ** 2).sum(axis=0) <= 1.0)


def make_phantom(
    shape: tuple[int, int, int] = (96, 72, 80),
    spacing: tuple[float, float, float] = (3.5, 3.0, 4.0),
    axcodes: str = "RAS",
    seed: int = 0,
    noise_hu: float = 10.0,
    modality: str = "CT",
) -> tuple[nib.Nifti1Image, dict[str, nib.Nifti1Image]]:
    """Ellipsoid abdomen. ``modality="MRI"`` maps HU to a positive, MR-like signal (air = 0);
    it is a synthetic stand-in for testing the MR path, not a physical MR simulation."""
    affine = ras_affine(spacing, shape, axcodes)
    xyz = world_coordinates(affine, shape)
    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[_inside(xyz, BODY)] = BODY.hu
    masks: dict[str, nib.Nifti1Image] = {}
    for organ in ORGANS:
        inside = _inside(xyz, organ)
        ct[inside] = organ.hu
        mimg = nib.Nifti1Image(inside.astype(np.uint8), affine)
        mimg.header.set_xyzt_units("mm")
        masks[organ.name] = mimg
    rng = np.random.default_rng(seed)
    ct += rng.normal(0.0, noise_hu, size=shape).astype(np.float32)
    if modality == "MRI":
        ct = (ct + 1000.0) * 0.5
        ct_int = np.clip(np.round(ct), 0, 32767).astype(np.int16)
    else:
        ct_int = np.clip(np.round(ct), -1024, 3071).astype(np.int16)
    img = nib.Nifti1Image(ct_int, affine)
    img.header.set_xyzt_units("mm")
    return img, masks


def write_phantom_case(out_dir: Path, **kwargs: object) -> Path:
    """Write the phantom in the TotalSegmentator layout: ct.nii.gz + segmentations/*.nii.gz."""
    ct, masks = make_phantom(**kwargs)  # type: ignore[arg-type]
    (out_dir / "segmentations").mkdir(parents=True, exist_ok=True)
    nib.save(ct, str(out_dir / "ct.nii.gz"))
    for name, mimg in masks.items():
        nib.save(mimg, str(out_dir / "segmentations" / f"{name}.nii.gz"))
    return out_dir
