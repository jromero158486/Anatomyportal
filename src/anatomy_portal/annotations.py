"""Save browser annotations as NIfTI masks with provenance.

The browser sends LPS geometry. Masks are reoriented to RAS and accepted only
when their shape and affine match the case reference grid.
"""

from __future__ import annotations

import json
import secrets
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from pydantic import BaseModel, Field

from anatomy_portal.io import load_nifti
from anatomy_portal.registry import reference_kind

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
REFERENCE_NOTES = {
    "manual": "Reference masks are the dataset's manual labels.",
    "analytic": "Reference masks are analytic phantom shapes.",
}
MODEL_REFERENCE_NOTE = (
    "Reference masks are TotalSegmentator outputs shipped with the dataset, not ground truth."
)


class Geometry(BaseModel):
    dimensions: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    direction: tuple[float, float, float, float, float, float, float, float, float]


class AnnotationMeta(BaseModel):
    geometry: Geometry
    reference_label: int = Field(0, ge=0, le=255)
    seed_slices: dict[str, list[int]] = Field(default_factory=dict)
    interpolated: bool = False
    client: dict[str, Any] = Field(default_factory=dict)


class AnnotationError(ValueError):
    pass


def lps_affine(g: Geometry) -> np.ndarray:
    """Index→LPS world affine; `direction[3a:3a+3]` is the world direction of voxel axis a."""
    a = np.eye(4)
    d = np.asarray(g.direction, dtype=float).reshape(3, 3)
    for axis in range(3):
        a[:3, axis] = d[axis] * g.spacing[axis]
    a[:3, 3] = g.origin
    return a


def decompress_exact(payload: bytes, expected: int) -> bytes:
    """Gunzip with a hard output cap (no decompression bombs)."""
    d = zlib.decompressobj(wbits=31)
    try:
        out = d.decompress(payload, expected + 1)
    except zlib.error as e:
        raise AnnotationError(f"bad gzip payload: {e}") from e
    if len(out) != expected or d.unconsumed_tail or not d.eof:
        raise AnnotationError(f"mask must have exactly {expected} voxels")
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int(np.logical_and(a, b).sum()) / total


def save_annotation(case_dir: Path, payload: bytes, meta: AnnotationMeta) -> dict[str, Any]:
    ref_img = load_nifti(case_dir / "labels.nii.gz")
    dims = tuple(meta.geometry.dimensions)
    if sorted(dims) != sorted(ref_img.shape):
        raise AnnotationError(f"grid {dims} does not match case grid {ref_img.shape}")
    raw = decompress_exact(payload, int(np.prod(dims)))
    mask = (np.frombuffer(raw, dtype=np.uint8).reshape(dims, order="F") > 0).astype(np.uint8)
    canon = nib.as_closest_canonical(nib.Nifti1Image(mask, LPS_TO_RAS @ lps_affine(meta.geometry)))
    if canon.shape != ref_img.shape or not np.allclose(canon.affine, ref_img.affine, atol=1e-3):
        raise AnnotationError("annotation geometry does not align with the case reference grid")
    data = np.asarray(canon.dataobj, dtype=np.uint8)

    labels = {
        lbl["id"]: lbl["name"]
        for lbl in json.loads((case_dir / "labels.json").read_text())["labels"]
    }
    voxel_ml = float(np.prod(ref_img.header.get_zooms()[:3])) / 1000.0
    voxels = int(data.sum())
    record: dict[str, Any] = {
        "case": case_dir.name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "voxels": voxels,
        "volume_ml": round(voxels * voxel_ml, 3),
        "seed_slices": meta.seed_slices,
        "interpolated": meta.interpolated,
        "client": meta.client,
        "reference": None,
        "note": REFERENCE_NOTES.get(reference_kind(case_dir), MODEL_REFERENCE_NOTE),
    }
    if meta.reference_label:
        if meta.reference_label not in labels:
            raise AnnotationError(f"unknown reference label {meta.reference_label}")
        ref = np.asarray(ref_img.dataobj) == meta.reference_label
        record["reference"] = {
            "id": meta.reference_label,
            "name": labels[meta.reference_label],
            "volume_ml": round(int(ref.sum()) * voxel_ml, 3),
            "dice": dice(data.astype(bool), ref),
        }

    out = case_dir / "annotations"
    out.mkdir(exist_ok=True)
    stem = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    record["id"] = stem
    nib.save(nib.Nifti1Image(data, ref_img.affine), out / f"{stem}.nii.gz")
    (out / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def list_annotations(case_dir: Path) -> list[dict[str, Any]]:
    out = case_dir / "annotations"
    if not out.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
