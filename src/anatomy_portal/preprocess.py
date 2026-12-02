"""Turn a raw case (CT + per-structure masks) into a canonical RAS+ case for the viewer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from anatomy_portal.geometry import geometry_of
from anatomy_portal.io import load_nifti
from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import LabelMap
from anatomy_portal.validate import CaseReport, validate_case


@dataclass
class PreprocessResult:
    out_dir: Path
    report: CaseReport
    labels: list[dict[str, object]] = field(default_factory=list)
    overlap_voxels: int = 0


MODALITIES = ("CT", "MRI")
MR_RANGE = (0, 32767)


def case_modality(case_dir: Path) -> str:
    """Modality of a preprocessed case (``ct.nii.gz`` holds the image volume for any modality)."""
    rec = case_dir / "run_record.json"
    mod = json.loads(rec.read_text()).get("modality") if rec.exists() else None
    return str(mod or "CT")


def display_window(case_dir: Path) -> list[float] | None:
    """Default [lower, upper] display range for MR (1st-99th percentile of the signal)."""
    rec = case_dir / "run_record.json"
    win = json.loads(rec.read_text()).get("display_window") if rec.exists() else None
    return [float(v) for v in win] if win else None


def mask_paths(case_dir: Path, labelmap: LabelMap) -> dict[str, Path]:
    seg = case_dir / "segmentations"
    return {n: p for n in labelmap.names() if (p := seg / f"{n}.nii.gz").exists()}


def _resample(path: Path, spacing: float, *, is_label: bool, background: float = -1024) -> None:
    img = sitk.ReadImage(str(path))
    old_spacing = np.asarray(img.GetSpacing())
    old_size = np.asarray(img.GetSize())
    new_size = [max(1, round(float(n))) for n in old_size * old_spacing / spacing]
    out = sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear,
        img.GetOrigin(),
        (spacing, spacing, spacing),
        img.GetDirection(),
        0 if is_label else background,
        img.GetPixelID(),
    )
    sitk.WriteImage(out, str(path), useCompression=True)


def preprocess_case(
    case_dir: Path,
    out_dir: Path,
    labelmap: LabelMap,
    *,
    spacing_mm: float | None = None,
    source: dict[str, object] | None = None,
    modality: str = "CT",
) -> PreprocessResult:
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, not {modality!r}")
    ct_path = case_dir / "ct.nii.gz"
    masks = mask_paths(case_dir, labelmap)
    report = validate_case(ct_path, masks, modality=modality)
    result = PreprocessResult(out_dir=out_dir, report=report)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not report.ok:
        (out_dir / "validation.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
        return result

    ct = nib.as_closest_canonical(load_nifti(ct_path))
    ct_data = np.asarray(ct.dataobj)
    lo, hi = (-1024, 3071) if modality == "CT" else MR_RANGE
    ct_int = np.clip(np.round(ct_data), lo, hi).astype(np.int16)
    canon_affine = np.asarray(ct.affine)
    out_ct = nib.Nifti1Image(ct_int, canon_affine)
    out_ct.header.set_xyzt_units("mm")

    labels = np.zeros(ct_int.shape, dtype=np.uint8)
    present: set[str] = set()
    for lbl in labelmap.labels:
        if lbl.name not in masks:
            continue
        m = np.asarray(nib.as_closest_canonical(load_nifti(masks[lbl.name])).dataobj) > 0
        result.overlap_voxels += int(np.count_nonzero(m & (labels > 0)))
        labels[m] = lbl.id
        present.add(lbl.name)
    out_lbl = nib.Nifti1Image(labels, canon_affine)
    out_lbl.header.set_xyzt_units("mm")

    ct_out, lbl_out = out_dir / "ct.nii.gz", out_dir / "labels.nii.gz"
    nib.save(out_ct, str(ct_out))
    nib.save(out_lbl, str(lbl_out))
    if spacing_mm:
        _resample(ct_out, spacing_mm, is_label=False, background=lo)
        _resample(lbl_out, spacing_mm, is_label=True)

    final_report = validate_case(ct_out, modality=modality)
    display_window = None
    if modality == "MRI":
        signal = np.asarray(load_nifti(ct_out).dataobj)
        p1, p99 = np.percentile(signal[signal > 0], [1, 99]) if (signal > 0).any() else (0, 1)
        display_window = [float(p1), float(max(p99, p1 + 1))]
    final_lbl = load_nifti(lbl_out)
    geom = geometry_of(final_lbl)
    counts = np.bincount(np.asarray(final_lbl.dataobj).ravel(), minlength=256)
    for lbl in labelmap.labels:
        voxels = int(counts[lbl.id])
        result.labels.append(
            {
                "id": lbl.id,
                "name": lbl.name,
                "color": lbl.color,
                "status": "present" if voxels else ("empty" if lbl.name in present else "absent"),
                "voxels": voxels,
                "volume_ml": round(voxels * geom.voxel_volume_mm3 / 1000.0, 3),
            }
        )
    (out_dir / "labels.json").write_text(
        json.dumps({"labelmap": labelmap.name, "labels": result.labels}, indent=2) + "\n"
    )
    (out_dir / "validation.json").write_text(
        json.dumps({"input": report.to_dict(), "output": final_report.to_dict()}, indent=2) + "\n"
    )
    inputs = [ct_path, *masks.values()]
    write_run_record(
        out_dir / "run_record.json",
        {
            "step": "preprocess",
            "modality": modality,
            "display_window": display_window,
            "source": source or {},
            "parameters": {
                "labelmap": labelmap.name,
                "orientation": "RAS (nibabel as_closest_canonical)",
                "spacing_mm": spacing_mm,
                "image_dtype": f"int16 clipped to [{lo}, {hi}]"
                + (" HU" if modality == "CT" else " (MR signal, arbitrary units, not normalised)"),
            },
            "overlap_voxels": result.overlap_voxels,
            "inputs": file_entries(inputs, case_dir),
            "outputs": file_entries([ct_out, lbl_out], out_dir),
        },
    )
    result.report = final_report
    return result
