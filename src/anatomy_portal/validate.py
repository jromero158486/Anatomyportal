"""Geometry and label checks for a CT volume and its segmentation masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import nibabel as nib
import numpy as np

from anatomy_portal.geometry import (
    Geometry,
    affines_close,
    geometry_of,
    obliquity_degrees,
    shear_degrees,
)
from anatomy_portal.io import load_nifti, read_sitk_geometry

HU_PLAUSIBLE = (-1100.0, 4000.0)
MAX_SHEAR_DEG = 0.01
WARN_OBLIQUE_DEG = 1.0
MAX_SPACING_MM = 10.0


class Status(StrEnum):
    PASS = "pass"  # noqa: S105
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


@dataclass
class MaskSummary:
    name: str
    voxels: int
    volume_ml: float
    values: list[int]


@dataclass
class CaseReport:
    ct_path: str
    geometry: Geometry | None = None
    checks: list[Check] = field(default_factory=list)
    masks: list[MaskSummary] = field(default_factory=list)
    hu_range: tuple[float, float] | None = None

    @property
    def ok(self) -> bool:
        return all(c.status != Status.FAIL for c in self.checks)

    def add(self, name: str, status: Status, detail: str) -> None:
        self.checks.append(Check(name, status, detail))

    def to_dict(self) -> dict[str, object]:
        return {
            "ct_path": self.ct_path,
            "ok": self.ok,
            "geometry": self.geometry.to_dict() if self.geometry else None,
            "hu_range": list(self.hu_range) if self.hu_range else None,
            "checks": [
                {"name": c.name, "status": c.status.value, "detail": c.detail} for c in self.checks
            ],
            "masks": [m.__dict__ for m in self.masks],
        }


def _check_header_forms(report: CaseReport, img: nib.Nifti1Image) -> None:
    sform, scode = img.header.get_sform(coded=True)
    qform, qcode = img.header.get_qform(coded=True)
    if sform is None and qform is None:
        report.add("sform_qform", Status.WARN, "no sform/qform code set; using fallback affine")
    elif sform is not None and qform is not None and not affines_close(sform, qform, atol_mm=1e-3):
        report.add(
            "sform_qform",
            Status.WARN,
            f"sform (code {int(scode)}) and qform (code {int(qcode)}) disagree; readers may differ",
        )
    else:
        report.add("sform_qform", Status.PASS, f"sform code {int(scode)}, qform code {int(qcode)}")


def _check_geometry(report: CaseReport, path: Path, geom: Geometry) -> None:
    if len(geom.shape) != 3:
        report.add("dimensionality", Status.FAIL, f"expected 3D, got shape {geom.shape}")
        return
    report.add("dimensionality", Status.PASS, f"shape {geom.shape}")

    if not np.isfinite(geom.affine).all() or abs(np.linalg.det(geom.affine[:3, :3])) < 1e-9:
        report.add("affine", Status.FAIL, "affine is non-finite or singular")
        return
    report.add("affine", Status.PASS, f"axcodes {''.join(geom.axcodes)}")

    if min(geom.spacing) <= 0 or max(geom.spacing) > MAX_SPACING_MM:
        report.add("spacing", Status.FAIL, f"implausible spacing {geom.spacing} mm")
    else:
        report.add(
            "spacing", Status.PASS, "spacing mm " + ", ".join(f"{s:.4g}" for s in geom.spacing)
        )

    shear = shear_degrees(geom.affine)
    if shear > MAX_SHEAR_DEG:
        report.add("orthogonality", Status.FAIL, f"sheared grid ({shear:.4f} deg)")
    else:
        report.add("orthogonality", Status.PASS, f"max shear {shear:.2e} deg")

    oblique = obliquity_degrees(geom.affine)
    report.add(
        "obliquity",
        Status.WARN if oblique > WARN_OBLIQUE_DEG else Status.PASS,
        f"max axis obliquity {oblique:.3f} deg",
    )

    try:
        itk = read_sitk_geometry(path)
    except Exception as exc:
        report.add("itk_cross_check", Status.FAIL, f"SimpleITK could not read header: {exc}")
        return
    same_size = itk.size_xyz == geom.shape
    same_affine = affines_close(itk.affine_ras(), geom.affine, atol_mm=1e-3)
    if same_size and same_affine:
        report.add("itk_cross_check", Status.PASS, "nibabel (RAS) and SimpleITK (LPS) agree")
    else:
        report.add(
            "itk_cross_check",
            Status.FAIL,
            f"size match={same_size}, affine match={same_affine} (sform/qform disagreement?)",
        )


def validate_case(
    ct_path: Path,
    mask_paths: dict[str, Path] | None = None,
    *,
    modality: str = "CT",
) -> CaseReport:
    report = CaseReport(ct_path=str(ct_path))
    try:
        img = load_nifti(ct_path)
    except Exception as exc:
        report.add("readable", Status.FAIL, str(exc))
        return report
    report.add("readable", Status.PASS, f"{type(img).__name__}")
    geom = geometry_of(img)
    report.geometry = geom
    _check_header_forms(report, img)
    _check_geometry(report, ct_path, geom)
    if not report.ok:
        return report

    data = np.asarray(img.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        report.add("intensities_finite", Status.FAIL, "NaN or inf voxels present")
        return report
    lo, hi = float(data.min()), float(data.max())
    report.hu_range = (lo, hi)
    if modality.upper() == "CT":
        plausible = HU_PLAUSIBLE[0] <= lo and hi <= HU_PLAUSIBLE[1] and lo < -500
        report.add(
            "hu_range",
            Status.PASS if plausible else Status.WARN,
            f"[{lo:.0f}, {hi:.0f}] HU (expected air near -1000 and max <= {HU_PLAUSIBLE[1]:.0f})",
        )

    for name, mpath in sorted((mask_paths or {}).items()):
        _check_mask(report, name, mpath, geom)
    return report


def _check_mask(report: CaseReport, name: str, path: Path, ct: Geometry) -> None:
    check = f"mask:{name}"
    try:
        mimg = load_nifti(path)
    except Exception as exc:
        report.add(check, Status.FAIL, f"unreadable: {exc}")
        return
    mgeom = geometry_of(mimg)
    if mgeom.shape != ct.shape:
        report.add(check, Status.FAIL, f"shape {mgeom.shape} != CT {ct.shape}")
        return
    if not affines_close(mgeom.affine, ct.affine, atol_mm=1e-2):
        report.add(check, Status.FAIL, "affine differs from CT (mask not in CT voxel grid)")
        return
    data = np.asarray(mimg.dataobj)
    if not np.issubdtype(data.dtype, np.integer):
        if not np.array_equal(data, np.round(data)):
            report.add(check, Status.FAIL, f"non-integer label values ({data.dtype})")
            return
        data = data.astype(np.int64)
    values = [int(v) for v in np.unique(data)]
    voxels = int(np.count_nonzero(data))
    volume_ml = voxels * ct.voxel_volume_mm3 / 1000.0
    report.masks.append(MaskSummary(name, voxels, round(volume_ml, 3), values))
    if voxels == 0:
        report.add(check, Status.WARN, "empty mask (structure outside the field of view?)")
    else:
        report.add(check, Status.PASS, f"{voxels} voxels, {volume_ml:.1f} mL, values {values}")
