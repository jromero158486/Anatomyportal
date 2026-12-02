"""Visible Human cryosection photographs aligned with the CT axial slices.

The male cryosections (2048x1216, 24-bit, planar RGB, 0.33 mm pixels) share slice numbers with the
fresh CT (``a_vmNNNN`` <-> ``c_vmNNNN``), so the z position comes from the CT header of the same
number. In-plane the photographs are not registered to the CT: each slice gets a 2D similarity
transform (signed axis permutation, scale, rotation, shift) fitted to the body outline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from scipy import ndimage, optimize

from anatomy_portal.io import load_nifti
from anatomy_portal.vhp import (
    BASE_URL,
    CASES,
    COURTESY,
    _get,
    _is_html,
    parse_header,
    parse_index,
    select,
    uncompress,
)

CRYO_ROWS, CRYO_COLS = 1216, 2048
CRYO_PX_MM = 0.33
CRYO_DIRS = ("abdomen", "thorax", "pelvis", "thighs", "head", "legs", "fullbody")
UPSAMPLE = 3
MIN_IOU = 0.7
# shift (CT px), log scale, rotation (rad) around the moment initialisation
BOUNDS = [(-40, 40), (-40, 40), (-0.15, 0.15), (-0.25, 0.25)]
SIGNED_PERMUTATIONS = [
    np.array(m, dtype=float)
    for m in (
        [[1, 0], [0, 1]],
        [[-1, 0], [0, 1]],
        [[1, 0], [0, -1]],
        [[-1, 0], [0, -1]],
        [[0, 1], [1, 0]],
        [[0, -1], [1, 0]],
        [[0, 1], [-1, 0]],
        [[0, -1], [-1, 0]],
    )
]


def read_cryo(data: bytes) -> np.ndarray:
    """``.raw(.Z)`` photograph -> (rows, cols, 3) uint8; the file stores the R, G, B planes."""
    raw = uncompress(data)
    if len(raw) != 3 * CRYO_ROWS * CRYO_COLS:
        raise ValueError(f"not a {CRYO_COLS}x{CRYO_ROWS} planar RGB image ({len(raw)} bytes)")
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(3, CRYO_ROWS, CRYO_COLS)
    return np.ascontiguousarray(planes.transpose(1, 2, 0))


def _clean(mask: np.ndarray, min_fraction: float) -> np.ndarray:
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.flatnonzero(sizes >= min_fraction * mask.size) + 1
    return np.isin(lab, keep)


def cryo_body_mask(rgb: np.ndarray) -> np.ndarray:
    """Tissue is red/yellow; the embedding gel is blue and the film/grey card are neutral."""
    r, _, b = (rgb[..., i].astype(np.int16) for i in range(3))
    tissue = (r > b + 15) & (r > 50)
    return _clean(ndimage.binary_opening(tissue, iterations=2), 0.002)


def ct_body_mask(hu: np.ndarray) -> np.ndarray:
    return _clean(ndimage.binary_opening(hu > -500, iterations=2), 0.002)


@dataclass
class Fit:
    matrix: np.ndarray  # cryo (row, col) = matrix @ ct (i, j) + offset
    offset: np.ndarray
    iou: float


def _moments(mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    pts = np.argwhere(mask).astype(float)
    c = pts.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    major = v[:, np.argmax(w)]
    return c, float(len(pts)), float(np.arctan2(major[1], major[0]))


def _rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _warp(
    img: np.ndarray, matrix: np.ndarray, offset: np.ndarray, shape: tuple[int, int], order: int = 1
) -> np.ndarray:
    return np.asarray(
        ndimage.affine_transform(img, matrix, offset, output_shape=shape, order=order)
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def largest(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n < 2:
        return mask
    return np.asarray(lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1)))))


def register(cryo_mask: np.ndarray, ct_mask: np.ndarray, ct_px_mm: float | None = None) -> Fit:
    """Fit cryo = A @ ct + t, A = s R(theta) P, on the trunk outline (largest component: the CT
    field of view can cut the arms), by moments then Powell on blurred masks, for every P."""
    cryo_mask, ct_mask = largest(cryo_mask), largest(ct_mask)
    c_ct, n_ct, _ = _moments(ct_mask)
    c_cr, n_cr, _ = _moments(cryo_mask)
    scale = ct_px_mm / CRYO_PX_MM if ct_px_mm else float(np.sqrt(n_cr / n_ct))
    src = cryo_mask.astype(np.float32)
    target = ndimage.gaussian_filter(ct_mask.astype(np.float32), 2.0)
    blurred = ndimage.gaussian_filter(src, 2.0 * scale)
    best: Fit | None = None
    for p in SIGNED_PERMUTATIONS:

        def params(x: np.ndarray, p: np.ndarray = p) -> tuple[np.ndarray, np.ndarray]:
            a = scale * np.exp(x[2]) * _rot(x[3]) @ p
            return a, c_cr + x[:2] * scale - a @ c_ct

        def cost(x: np.ndarray, params: Any = params) -> float:
            a, t = params(x)
            w = _warp(blurred, a, t, ct_mask.shape)
            return -2 * float((w * target).sum()) / float(w.sum() + target.sum() + 1e-6)

        res = optimize.minimize(
            cost,
            np.zeros(4),
            method="Powell",
            bounds=BOUNDS,
            options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 400},
        )
        a, t = params(res.x)
        fit = Fit(a, t, _iou(_warp(src, a, t, ct_mask.shape) > 0.5, ct_mask))
        if best is None or fit.iou > best.iou:
            best = fit
    assert best is not None
    return best


def _corners_lps(affine: np.ndarray, shape: tuple[int, int], k: int) -> list[list[float]]:
    """World (LPS) positions of the image's top-left, top-right and bottom-left edges."""
    ni, nj = shape
    pts = [(-0.5, -0.5), (ni - 0.5, -0.5), (-0.5, nj - 0.5)]
    out = []
    for i, j in pts:
        x, y, z = (affine @ np.array([i, j, k, 1.0]))[:3]
        out.append([round(float(-x), 3), round(float(-y), 3), round(float(z), 3)])
    return out


def render_slice(
    rgb: np.ndarray, fit: Fit, shape: tuple[int, int], f: int = UPSAMPLE
) -> Image.Image:
    """Cryo photograph resampled onto the CT slice grid (x = i, y = j), ``f`` x finer."""
    a = fit.matrix / f
    t = fit.offset + fit.matrix @ np.full(2, 0.5 / f - 0.5)
    out_shape = (shape[0] * f, shape[1] * f)
    chans = [_warp(rgb[..., c].astype(np.float32), a, t, out_shape) for c in range(3)]
    arr = np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(arr.transpose(1, 0, 2)))


def _write(case_dir: Path, slices: list[dict[str, Any]], meta: dict[str, Any]) -> Path:
    out = case_dir / "cryo.json"
    out.write_text(json.dumps({**meta, "slices": sorted(slices, key=lambda s: s["k"])}, indent=2))
    return out


def synthetic_cryo(case_dir: Path, every: int = 8) -> Path:
    """Test fixture: label-coloured 'photographs' on the CT grid (identity alignment)."""
    ct = load_nifti(case_dir / "ct.nii.gz")
    hu = np.asarray(ct.dataobj)
    labels = np.asarray(load_nifti(case_dir / "labels.nii.gz").dataobj)
    palette = np.array(
        [[205, 170, 140]]
        + [
            [150 + 40 * (v % 3), 40 + 30 * (v % 4), 50 + 25 * (v % 5)]
            for v in range(1, int(labels.max()) + 1)
        ],
        dtype=np.uint8,
    )
    (case_dir / "cryo").mkdir(exist_ok=True)
    slices = []
    ks = [k for k in range(0, hu.shape[2], every) if labels[..., k].any()]
    for k in ks:
        rgb = np.where(ct_body_mask(hu[..., k])[..., None], palette[labels[..., k]], 0)
        name = f"synthetic_{k:04d}"
        img = Image.fromarray(np.ascontiguousarray(rgb.astype(np.uint8).transpose(1, 0, 2)))
        img.save(case_dir / "cryo" / f"{name}.webp", quality=85)
        slices.append(
            {
                "name": name,
                "k": k,
                "z_mm": float((ct.affine @ [0, 0, k, 1])[2]),
                "corners_lps": _corners_lps(ct.affine, hu.shape[:2], k),
                "iou": 1.0,
            }
        )
    meta = {
        "method": "synthetic",
        "credit": None,
        "note": "Synthetic test colours, not a photograph.",
    }
    return _write(case_dir, slices, meta)


def fetch_cryo(
    case_dir: Path,
    cache: Path,
    *,
    count: int,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Download ``count`` cryosections at CT slice numbers of ``case_dir`` and align them."""
    sel = CASES[case_dir.name]
    ct = load_nifti(case_dir / "ct.nii.gz")
    hu = np.asarray(ct.dataobj)
    z0, dz = float(ct.affine[2, 3]), float(ct.affine[2, 2])
    budget = [max_bytes]
    with httpx.Client(transport=transport, follow_redirects=True, timeout=120) as client:

        def cached(rel: str, size: int | None = None) -> bytes:
            p = cache / rel
            if p.exists() and (size is None or p.stat().st_size == size) and not _is_html(p):
                return p.read_bytes()
            data = _get(client, f"{BASE_URL}/{rel}", budget)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return data

        index = parse_index(cached("INDEX").decode("latin-1"))
        headers = [
            parse_header(
                n[: -len(".fre.txt")],
                cached(f"radiological/normalCTHeaders/{n}", s).decode("latin-1"),
            )
            for n, s in sorted(index["radiological/normalCTHeaders"].items())
            if n.endswith(".fre.txt")
        ]
        z_of = {int(h.name[4:]): h.location_mm for h in select(headers, sel)}
        where: dict[int, str] = {}
        for d in reversed(CRYO_DIRS):
            for fname in index.get(f"Fullcolor/{d}", {}):
                if fname.startswith("a_vm") and fname.endswith(".raw.Z"):
                    where[int(fname[4:8])] = d
        nk = hu.shape[2]
        cands = sorted(n for n, z in z_of.items() if n in where and 2 <= (z - z0) / dz <= nk - 3)
        if not cands:
            raise RuntimeError("no cryosection shares a slice number with this CT")
        picks = [cands[round(i)] for i in np.linspace(0, len(cands) - 1, min(count, len(cands)))]
        rels = {n: f"Fullcolor/{where[n]}/a_vm{n}.raw.Z" for n in picks}
        planned = sum(
            index[f"Fullcolor/{where[n]}"][f"a_vm{n}.raw.Z"]
            for n in picks
            if not (cache / rels[n]).exists()
        )
        if planned > budget[0]:
            raise RuntimeError(f"cryosections need {planned / 1e6:.1f} MB, above the cap")
        (case_dir / "cryo").mkdir(exist_ok=True)
        slices, rejected = [], []
        for n in picks:
            data = cached(rels[n], index[f"Fullcolor/{where[n]}"][f"a_vm{n}.raw.Z"])
            rgb = read_cryo(data)
            k = round((z_of[n] - z0) / dz)
            ct_mask = ct_body_mask(hu[..., k])
            fit = register(cryo_body_mask(rgb), ct_mask, float(abs(ct.affine[0, 0])))
            trunk = (
                _warp(
                    largest(cryo_body_mask(rgb)).astype(np.float32),
                    fit.matrix,
                    fit.offset,
                    ct_mask.shape,
                )
                > 0.5
            )
            shifted = {
                round(dk * dz, 1): _iou(trunk, largest(ct_body_mask(hu[..., k + dk])))
                for dk in (-2, -1, 0, 1, 2)
            }
            entry = {
                "name": f"a_vm{n}",
                "source": rels[n],
                "sha256": hashlib.sha256(data).hexdigest(),
                "k": k,
                "z_mm": z_of[n],
                "iou": round(fit.iou, 4),
                "iou_by_dz_mm": {str(kk): round(v, 4) for kk, v in shifted.items()},
                "scale_ct_px_per_photo_px": round(
                    float(1 / np.sqrt(abs(np.linalg.det(fit.matrix)))), 4
                ),
            }
            if fit.iou < MIN_IOU:
                rejected.append(entry)
                continue
            render_slice(rgb, fit, ct_mask.shape).save(
                case_dir / "cryo" / f"a_vm{n}.webp", quality=82
            )
            entry["corners_lps"] = _corners_lps(ct.affine, ct_mask.shape, k)
            slices.append(entry)
    meta = {
        "method": "2D similarity per slice (signed axis permutation + scale + rotation + shift), "
        "fitted to the body outline; approximate, not a deformable registration",
        "credit": COURTESY,
        "dataset": "visible_human_male",
        "min_iou": MIN_IOU,
        "rejected": rejected,
        "bytes_downloaded": max_bytes - budget[0],
        "max_bytes": max_bytes,
    }
    return _write(case_dir, slices, meta)
