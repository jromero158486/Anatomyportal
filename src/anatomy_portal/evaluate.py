"""Evaluate sparse annotations and stored predictions against full reference masks."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from anatomy_portal.agreement import label_agreement
from anatomy_portal.geometry import affines_close, geometry_of
from anatomy_portal.io import load_nifti
from anatomy_portal.preprocess import case_modality
from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import Label, LabelMap, load_labelmap, reference_kind
from anatomy_portal.segment import prediction_dir

AXIS = 2  # axial slices in the canonical RAS grid
SPARSE_METHODS = ("nearest", "sdf", "random-walker")
SCORED_REFERENCES = ("manual", "analytic")


class EvaluationError(RuntimeError):
    pass


def annotated_slices(mask: np.ndarray, k: int) -> np.ndarray:
    """k evenly spaced axial slices across the organ's extent, endpoints included."""
    zs = np.flatnonzero(np.any(mask, axis=(0, 1)))
    if zs.size == 0:
        return zs
    if k < 2:
        raise ValueError("k must be >= 2 (first and last slice)")
    return np.unique(np.round(np.linspace(zs[0], zs[-1], k)).astype(int))


def _xy_crop(mask: np.ndarray, zs: np.ndarray, pad: int) -> tuple[slice, slice]:
    xy = np.any(mask[:, :, zs], axis=2)
    xs, ys = np.flatnonzero(np.any(xy, axis=1)), np.flatnonzero(np.any(xy, axis=0))
    return (
        slice(max(0, xs[0] - pad), min(mask.shape[0], xs[-1] + pad + 1)),
        slice(max(0, ys[0] - pad), min(mask.shape[1], ys[-1] + pad + 1)),
    )


def nearest_slice(
    mask: np.ndarray, zs: np.ndarray, ct: np.ndarray, spacing: Sequence[float]
) -> np.ndarray:
    """Baseline: every slice copies the closest annotated slice."""
    out = np.zeros(mask.shape, dtype=bool)
    for z in range(zs[0], zs[-1] + 1):
        out[:, :, z] = mask[:, :, zs[np.argmin(np.abs(zs - z))]]
    return out


def _sdf2d(sl: np.ndarray, sampling: Sequence[float]) -> np.ndarray:
    if not sl.any():
        return np.full(sl.shape, 1e4)
    out: np.ndarray = ndimage.distance_transform_edt(~sl, sampling=sampling)
    inside: np.ndarray = ndimage.distance_transform_edt(sl, sampling=sampling)
    return np.asarray(out - inside)


def sdf_interpolation(
    mask: np.ndarray, zs: np.ndarray, ct: np.ndarray, spacing: Sequence[float]
) -> np.ndarray:
    """Shape-based 2D interpolation: blend in-plane signed distance maps between slices."""
    out = np.zeros(mask.shape, dtype=bool)
    # Blended contours stay inside the union of the two key slices, so the crop is exact.
    cx, cy = _xy_crop(mask, zs, pad=1)
    sampling = spacing[:2]
    prev = _sdf2d(mask[cx, cy, zs[0]], sampling)
    for z0, z1 in itertools.pairwise(zs):
        nxt = _sdf2d(mask[cx, cy, z1], sampling)
        for z in range(z0, z1 + 1):
            t = (z - z0) / (z1 - z0)
            out[cx, cy, z] = (1 - t) * prev + t * nxt < 0
        prev = nxt
    return out


def random_walker_3d(
    mask: np.ndarray,
    zs: np.ndarray,
    ct: np.ndarray,
    spacing: Sequence[float],
    *,
    pad: int = 8,
    beta: float = 130.0,
    window: tuple[float, float] | None = (-200.0, 300.0),
) -> np.ndarray:
    """Volumetric propagation: 3D random walker on image intensities seeded by the key slices.

    Seeds: the annotated organ (1), the rest of each key slice and the crop border (2).
    ``window`` is an intensity range (soft-tissue HU for CT); ``None`` uses the 1st-99th
    percentile of the crop, for MR whose signal has no absolute scale.
    """
    from skimage.segmentation import random_walker

    cx, cy = _xy_crop(mask, zs, pad=pad)
    cz = slice(int(zs[0]), int(zs[-1]) + 1)
    img = ct[cx, cy, cz].astype(np.float32)
    if window is None:
        p1, p99 = np.percentile(img, [1, 99])
        window = (float(p1), float(max(p99, p1 + 1)))
    img = np.clip(img, *window)
    img = (img - window[0]) / (window[1] - window[0])
    seeds = np.zeros(img.shape, dtype=np.int8)
    seeds[[0, -1], :, :] = 2
    seeds[:, [0, -1], :] = 2
    for z in zs:
        sl = mask[cx, cy, z]
        seeds[:, :, z - zs[0]] = np.where(sl, 1, 2)
    if not (seeds == 0).any():
        lab = seeds == 1
    else:
        lab = random_walker(img, seeds, beta=beta, mode="cg_j", tol=1e-5, spacing=spacing) == 1
    out = np.zeros(mask.shape, dtype=bool)
    out[cx, cy, cz] = lab
    return out


SparseMethod = Callable[[np.ndarray, np.ndarray, np.ndarray, Sequence[float]], np.ndarray]
METHODS: dict[str, SparseMethod] = {
    "nearest": nearest_slice,
    "sdf": sdf_interpolation,
    "random-walker": random_walker_3d,
}


def _score(
    ref: np.ndarray, pred: np.ndarray, spacing: Sequence[float], lbl: Label
) -> dict[str, Any]:
    rows = label_agreement(ref, pred, spacing, [lbl])
    if not rows:
        raise EvaluationError(f"{lbl.name}: empty in reference and prediction")
    r = rows[0]
    r["volume_error_pct"] = (
        round(100.0 * r["volume_diff_ml"] / r["reference_ml"], 2) if r["reference_ml"] else None
    )
    return r


def evaluate_case(
    case_dir: Path,
    organs: Sequence[str],
    ks: Sequence[int],
    methods: Sequence[str],
    *,
    labelmap: LabelMap | None = None,
) -> list[dict[str, Any]]:
    labelmap = labelmap or load_labelmap(
        json.loads((case_dir / "labels.json").read_text())["labelmap"]
    )
    by_name = {lbl.name: lbl for lbl in labelmap.labels}
    ref_img = load_nifti(case_dir / "labels.nii.gz")
    ref = np.asarray(ref_img.dataobj, dtype=np.uint8)
    spacing = geometry_of(ref_img).spacing
    ct = np.asarray(load_nifti(case_dir / "ct.nii.gz").dataobj, dtype=np.int16)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    mr = case_modality(case_dir) == "MRI"
    rows: list[dict[str, Any]] = []
    preds: dict[str, np.ndarray] = {}
    for m in methods:
        if m.startswith("model:"):
            path = prediction_dir(case_dir, m.removeprefix("model:")) / "labels.nii.gz"
            if not path.exists():
                raise EvaluationError(f"{case_dir.name}: no stored prediction {path}")
            img = load_nifti(path)
            if img.shape != ref.shape or not affines_close(np.asarray(img.affine), ref_img.affine):
                raise EvaluationError(f"{path} is not on the case reference grid")
            preds[m] = np.asarray(img.dataobj, dtype=np.uint8)
        elif m not in METHODS:
            raise EvaluationError(f"unknown method {m!r}; known: {[*METHODS, 'model:<id>']}")
    for organ in organs:
        if organ not in by_name:
            raise EvaluationError(f"unknown organ {organ!r}")
        lbl = by_name[organ]
        mask = ref == lbl.id
        if not mask.any():
            continue
        base = {"case": case_dir.name, "organ": organ, "modality": "MRI" if mr else "CT"}
        for m, pred in preds.items():
            row = _score(ref, pred, spacing, lbl)
            rows.append({**base, "method": m, "k": None, "annotated_ml": 0.0, **row})
        for k in ks:
            zs = annotated_slices(mask, k)
            sparse = np.zeros_like(mask)
            sparse[:, :, zs] = mask[:, :, zs]
            for m in methods:
                if m not in METHODS:
                    continue
                t0 = time.perf_counter()
                if m == "random-walker" and mr:
                    out = random_walker_3d(sparse, zs, ct, spacing, window=None)
                else:
                    out = METHODS[m](sparse, zs, ct, spacing)
                runtime = time.perf_counter() - t0
                row = _score(ref, out.astype(np.uint8) * lbl.id, spacing, lbl)
                rows.append(
                    {
                        **base,
                        "method": m,
                        "k": int(zs.size),
                        "slices": [int(z) for z in zs],
                        "annotated_ml": round(float(sparse.sum()) * voxel_ml, 3),
                        "runtime_s": round(runtime, 3),
                        **row,
                    }
                )
    return rows


def bootstrap_ci(
    values: Sequence[float], *, n: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float] | None:
    """Percentile bootstrap CI of the mean over cases; None for fewer than 2 values."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    a = (1 - level) / 2
    return round(float(np.quantile(means, a)), 4), round(float(np.quantile(means, 1 - a)), 4)


def summarise_runs(rows: Sequence[dict[str, Any]], *, seed: int = 0) -> list[dict[str, Any]]:
    """Per (method, k, organ): mean Dice/HD95 over cases with a bootstrap CI on Dice."""
    groups: dict[tuple[str, int | None, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["method"], r["k"], r["organ"]), []).append(r)
    out = []
    for (method, k, organ), rs in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1] or 0)):
        dice = [r["dice"] for r in rs]
        hd = [r["hd95_mm"] for r in rs if r["hd95_mm"] is not None]
        vol = [r["volume_error_pct"] for r in rs if r["volume_error_pct"] is not None]
        out.append(
            {
                "method": method,
                "k": k,
                "organ": organ,
                "cases": len(rs),
                "mean_dice": round(float(np.mean(dice)), 4),
                "dice_ci95": bootstrap_ci(dice, seed=seed),
                "mean_hd95_mm": round(float(np.mean(hd)), 2) if hd else None,
                "mean_abs_volume_error_pct": round(float(np.mean(np.abs(vol))), 2) if vol else None,
            }
        )
    return out


def metric_note(kinds: dict[str, str]) -> tuple[str, str]:
    if kinds and all(v in SCORED_REFERENCES for v in kinds.values()):
        return "accuracy", "Scores against manual (or analytic phantom) reference labels."
    return "agreement", (
        "At least one case has a model-generated or unverified reference: scores are agreement, "
        "not accuracy."
    )


def render_report(result: dict[str, Any]) -> str:
    lines = [
        f"Evaluation: {result['name']}",
        "",
        f"Metric kind: {result['metric_kind']}. {result['note']}",
        *(
            [
                "Model rows: overlap of these cases with the model's training data is not fully "
                "ruled out.",
            ]
            if result["metric_kind"] == "accuracy"
            and any(str(s["method"]).startswith("model:") for s in result["summary"])
            else []
        ),
        "Intended for anatomy study and research; not for diagnosis.",
        "",
        "Cases: " + ", ".join(f"{c} ({k})" for c, k in result["reference_kinds"].items()),
        "",
        "Method\tk\tOrgan\tCases\tDice\t95% CI\tHD95 mm\tabs vol err %",
    ]
    for s in result["summary"]:
        ci = "n/a" if s["dice_ci95"] is None else f"{s['dice_ci95'][0]:.3f}-{s['dice_ci95'][1]:.3f}"
        hd = "n/a" if s["mean_hd95_mm"] is None else f"{s['mean_hd95_mm']:.1f}"
        ve = s["mean_abs_volume_error_pct"]
        vol = "n/a" if ve is None else f"{ve:.1f}"
        lines.append(
            f"{s['method']}\t{s['k'] if s['k'] is not None else '-'}\t{s['organ']}\t"
            f"{s['cases']}\t{s['mean_dice']:.3f}\t{ci}\t{hd}\t{vol}"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    case_dirs: Sequence[Path],
    organs: Sequence[str],
    ks: Sequence[int],
    methods: Sequence[str],
    out_dir: Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    if not case_dirs:
        raise EvaluationError("no cases")
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    kinds: dict[str, str] = {}
    inputs: list[dict[str, object]] = []
    for case in case_dirs:
        kinds[case.name] = reference_kind(case)
        rows += evaluate_case(case, organs, ks, methods)
        files = [case / "ct.nii.gz", case / "labels.nii.gz"] + [
            prediction_dir(case, m.removeprefix("model:")) / "labels.nii.gz"
            for m in methods
            if m.startswith("model:")
        ]
        inputs += [{**e, "case": case.name} for e in file_entries(files, case)]
    kind, note = metric_note(kinds)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "step": "evaluate",
        "name": out_dir.name,
        "metric_kind": kind,
        "note": note,
        "reference_kinds": kinds,
        "parameters": {
            "organs": list(organs),
            "k": list(ks),
            "methods": list(methods),
            "axis": "axial (RAS z)",
            "slice_selection": "evenly spaced across the reference extent, endpoints included",
            "bootstrap": {"resamples": 2000, "seed": seed, "level": 0.95, "unit": "case"},
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
        "summary": summarise_runs(rows, seed=seed),
        "rows": rows,
        "inputs": inputs,
    }
    write_run_record(out_dir / "evaluation.json", result)
    stored: dict[str, Any] = json.loads((out_dir / "evaluation.json").read_text())
    (out_dir / "report.txt").write_text(render_report(stored), encoding="utf-8")
    return stored


def case_evaluations(root: Path, case_id: str) -> list[dict[str, Any]]:
    """Stored evaluation runs that include a case, reduced to that case's rows."""
    if not root.is_dir():
        return []
    out = []
    keep = ("organ", "method", "k", "dice", "hd95_mm", "volume_error_pct", "runtime_s")
    for p in sorted(root.glob("*/evaluation.json")):
        rec = json.loads(p.read_text())
        rows = [{f: r.get(f) for f in keep} for r in rec["rows"] if r["case"] == case_id]
        if rows:
            out.append(
                {
                    "name": rec["name"],
                    "metric_kind": rec["metric_kind"],
                    "note": rec["note"],
                    "reference_kind": rec["reference_kinds"].get(case_id),
                    "rows": rows,
                }
            )
    return out
