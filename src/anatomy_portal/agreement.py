"""Per-structure overlap, surface-distance and volume metrics on a shared voxel grid."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import SimpleITK as sitk

from anatomy_portal.registry import Label

AGREEMENT_NOTE = (
    "Agreement with the dataset reference masks (TotalSegmentator outputs, not ground truth). "
    "Reference cases may overlap the model's training data, so this is not an accuracy estimate."
)
MANUAL_NOTE = (
    "Scored against the dataset's manual reference labels. Overlap with the model's training "
    "data is not fully ruled out (see the dataset notes)."
)


def reference_note(kind: str) -> str:
    return MANUAL_NOTE if kind == "manual" else AGREEMENT_NOTE


def _bbox(mask: np.ndarray, pad: int) -> tuple[slice, ...]:
    idx = np.nonzero(mask)
    return tuple(
        slice(max(0, int(i.min()) - pad), min(n, int(i.max()) + pad + 1))
        for i, n in zip(idx, mask.shape, strict=True)
    )


def _surface(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels (6-connectivity); voxels on the volume border count as boundary."""
    inner = mask.copy()
    for axis in range(3):
        for shift in (1, -1):
            nb = np.roll(mask, shift, axis=axis)
            edge = [slice(None)] * 3
            edge[axis] = slice(0, 1) if shift == 1 else slice(-1, None)
            nb[tuple(edge)] = False
            inner &= nb
    return np.asarray(mask & ~inner, dtype=bool)


def _distance_to(mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Euclidean distance (mm) from each voxel centre to the nearest boundary voxel of `mask`."""
    surf = sitk.GetImageFromArray(_surface(mask).astype(np.uint8).transpose(2, 1, 0))
    surf.SetSpacing(tuple(float(s) for s in spacing))
    dist = sitk.SignedMaurerDistanceMap(
        surf, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
    )
    return np.asarray(np.abs(sitk.GetArrayFromImage(dist).transpose(2, 1, 0)), dtype=np.float64)


def surface_distances(
    ref: np.ndarray, pred: np.ndarray, spacing: Sequence[float]
) -> tuple[float, float] | None:
    """(HD95, mean symmetric surface distance) in mm; None if either mask is empty.

    HD95 is the larger of the two directed 95th-percentile boundary distances.
    """
    if not ref.any() or not pred.any():
        return None
    box = _bbox(ref | pred, pad=2)
    r, p = ref[box], pred[box]
    sr, sp = _surface(r), _surface(p)
    d_pr = _distance_to(r, spacing)[sp]
    d_rp = _distance_to(p, spacing)[sr]
    hd95 = max(float(np.percentile(d_pr, 95)), float(np.percentile(d_rp, 95)))
    assd = float((d_pr.sum() + d_rp.sum()) / (d_pr.size + d_rp.size))
    return hd95, assd


def label_agreement(
    ref: np.ndarray,
    pred: np.ndarray,
    spacing: Sequence[float],
    labels: Sequence[Label],
) -> list[dict[str, Any]]:
    if ref.shape != pred.shape:
        raise ValueError(f"grid mismatch: reference {ref.shape} vs prediction {pred.shape}")
    voxel_ml = float(np.prod(spacing)) / 1000.0
    out: list[dict[str, Any]] = []
    for lbl in labels:
        r, p = ref == lbl.id, pred == lbl.id
        tp = int(np.count_nonzero(r & p))
        fp = int(np.count_nonzero(p & ~r))
        fn = int(np.count_nonzero(r & ~p))
        nr, np_ = tp + fn, tp + fp
        if nr == 0 and np_ == 0:
            continue
        dist = surface_distances(r, p, spacing)
        out.append(
            {
                "id": lbl.id,
                "name": lbl.name,
                "status": "both" if nr and np_ else ("missed" if nr else "extra"),
                "reference_ml": round(nr * voxel_ml, 3),
                "prediction_ml": round(np_ * voxel_ml, 3),
                "volume_diff_ml": round((np_ - nr) * voxel_ml, 3),
                "dice": round(2.0 * tp / (nr + np_), 4),
                "hd95_mm": None if dist is None else round(dist[0], 2),
                "assd_mm": None if dist is None else round(dist[1], 2),
                "tp_voxels": tp,
                "fp_voxels": fp,
                "fn_voxels": fn,
            }
        )
    return out


def summarise(rows: Sequence[dict[str, Any]], not_annotated: Sequence[str] = ()) -> dict[str, Any]:
    """Summary over the structures the reference annotates; `not_annotated` ones are skipped."""
    skip = set(not_annotated)
    rows = [r for r in rows if r["name"] not in skip]
    both = [r for r in rows if r["status"] == "both"]
    return {
        "structures": len(rows),
        "not_annotated": sorted(skip),
        "missed": [r["name"] for r in rows if r["status"] == "missed"],
        "extra": [r["name"] for r in rows if r["status"] == "extra"],
        "mean_dice": round(float(np.mean([r["dice"] for r in rows])), 4) if rows else None,
        "median_hd95_mm": round(float(np.median([r["hd95_mm"] for r in both])), 2)
        if both
        else None,
    }
