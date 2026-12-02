"""NLM Visible Human male CT: parse the GE header dumps, fetch one series, assemble a RAS NIfTI.

Images are raw GE Genesis files (3416-byte header + 512x512 big-endian uint16, HU = value - 1024),
Unix-compressed (``.Z``). The per-slice text header dumps carry location, pixel size and centre.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx
import nibabel as nib
import numpy as np

from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import Dataset

BASE_URL = "https://data.lhncbc.nlm.nih.gov/public/Visible-Human/Male-Images"
HEADER_BYTES = 3416
HU_OFFSET = -1024
COURTESY = "Courtesy of the U.S. National Library of Medicine"
INDEX_SECTION = re.compile(r"^\./Male/(?P<dir>[^:]+):\s*$")
INDEX_ENTRY = re.compile(
    r"^-\S+\s+\d+\s+\S+\s+\S+\s+(?P<size>\d+)\s+\S+\s+\d+\s+\S+\s+(?P<name>\S+)$"
)


@dataclass(frozen=True)
class Selection:
    """One fresh-CT series block with a single pixel size and slice thickness."""

    series: str
    pixel_mm: float
    thickness_mm: float
    title: str


# Series 2 at 0.898 mm / 3 mm covers thorax to thighs (S +117 .. -565 mm) on one grid.
CASES: dict[str, Selection] = {
    "vhp_m_ct3": Selection("2", 0.898438, 3.0, "Visible Human male, fresh CT, 3 mm, thorax-thighs"),
}


@dataclass(frozen=True)
class SliceHeader:
    name: str
    series: str
    location_mm: float
    pixel_mm: float
    thickness_mm: float
    center_r: float
    center_a: float
    rows: int
    cols: int


def _field(text: str, key: str) -> str:
    m = re.search(re.escape(key) + r"\.*:\s*(\S+)", text)
    if not m:
        raise ValueError(f"header field {key!r} not found")
    return m.group(1)


def parse_header(name: str, text: str) -> SliceHeader:
    return SliceHeader(
        name=name,
        series=_field(text, "Series Number"),
        location_mm=float(_field(text, "Image location")),
        pixel_mm=float(_field(text, "Image pixel size - X")),
        thickness_mm=float(_field(text, "Slice Thickness (mm)")),
        center_r=float(_field(text, "Center R coord of plane image")),
        center_a=float(_field(text, "Center A coord of plane image")),
        rows=int(_field(text, "Image matrix size - Y")),
        cols=int(_field(text, "Image matrix size - X")),
    )


def parse_index(text: str) -> dict[str, dict[str, int]]:
    """``ls -lR`` style INDEX -> {directory: {file name: bytes}}."""
    out: dict[str, dict[str, int]] = {}
    cur: dict[str, int] | None = None
    for line in text.splitlines():
        if m := INDEX_SECTION.match(line):
            cur = out.setdefault(m["dir"], {})
        elif cur is not None and (m := INDEX_ENTRY.match(line)):
            cur[m["name"]] = int(m["size"])
    return out


def uncompress(data: bytes) -> bytes:
    """Decode Unix ``compress`` (LZW, .Z) via gzip, which reads that format."""
    if data[:2] != b"\x1f\x9d":
        return data
    gzip = shutil.which("gzip")
    if not gzip:
        raise RuntimeError("gzip is needed to decode Unix-compressed (.Z) VHP images")
    return subprocess.run([gzip, "-dc"], input=data, capture_output=True, check=True).stdout  # noqa: S603


def read_slice(data: bytes, rows: int = 512, cols: int = 512) -> np.ndarray:
    raw = uncompress(data)
    if len(raw) != HEADER_BYTES + rows * cols * 2 or raw[:4] != b"IMGF":
        raise ValueError(f"not a {cols}x{rows} GE Genesis image ({len(raw)} bytes)")
    px = np.frombuffer(raw, dtype=">u2", offset=HEADER_BYTES).reshape(rows, cols)
    return px.astype(np.int16) + np.int16(HU_OFFSET)


def select(headers: Iterable[SliceHeader], sel: Selection) -> list[SliceHeader]:
    """Slices of one series block, inferior to superior."""
    hs = [
        h
        for h in headers
        if h.series == sel.series
        and abs(h.pixel_mm - sel.pixel_mm) < 1e-4
        and abs(h.thickness_mm - sel.thickness_mm) < 1e-4
    ]
    return sorted(hs, key=lambda h: h.location_mm)


MAX_GAP_SLICES = 2.0


def resample_z(
    locations: list[float], images: list[np.ndarray], step_mm: float
) -> tuple[np.ndarray, list[float], float]:
    """Linearly resample axial slices at arbitrary (sorted) table locations onto a uniform grid.

    The source series has small offsets and isolated missing slices; gaps wider than
    ``MAX_GAP_SLICES * step_mm`` are refused rather than invented.
    """
    z = np.asarray(locations, dtype=float)
    max_gap = float(np.max(np.diff(z)))
    if np.any(np.diff(z) <= 0) or max_gap > MAX_GAP_SLICES * step_mm + 1e-3:
        raise ValueError(f"slice locations not increasing or gap {max_gap} mm too wide")
    # Anchor the grid on the most common sub-grid so most source slices are kept unchanged.
    residues = np.round(np.mod(z - z[0], step_mm), 3) % step_mm
    vals, counts = np.unique(residues, return_counts=True)
    start = z[0] + float(vals[np.argmax(counts)])
    start -= np.floor((start - z[0]) / step_mm + 1e-6) * step_mm
    grid = list(np.arange(start, z[-1] + 1e-6, step_mm))
    stack = np.stack(images, axis=-1).astype(np.float32)
    out = np.empty((*stack.shape[:2], len(grid)), dtype=np.int16)
    for k, zk in enumerate(grid):
        j = int(np.clip(np.searchsorted(z, zk, side="right") - 1, 0, len(z) - 2))
        t = (zk - z[j]) / (z[j + 1] - z[j])
        out[..., k] = np.round((1 - t) * stack[..., j] + t * stack[..., j + 1]).astype(np.int16)
    return out, [float(g) for g in grid], max_gap


def assemble(
    headers: list[SliceHeader], images: list[np.ndarray], step_mm: float
) -> tuple[nib.Nifti1Image, dict[str, float | int]]:
    """Stack axial slices (inferior -> superior) into a volume on a uniform z grid.

    GE axial images (supine, head first) run patient right -> left along columns and anterior ->
    posterior along rows, so i and j map to -R and -A; k is the table location (S).
    """
    if len(headers) < 2 or len(headers) != len(images):
        raise ValueError("need at least two slices with one image each")
    h0 = headers[0]
    for h in headers:
        same = (h.pixel_mm, h.center_r, h.center_a, h.rows, h.cols)
        if same != (h0.pixel_mm, h0.center_r, h0.center_a, h0.rows, h0.cols):
            raise ValueError(f"{h.name}: grid differs from {h0.name}")
    locs = [h.location_mm for h in headers]
    vol, grid, max_gap = resample_z(locs, [im.T for im in images], step_mm)
    px = h0.pixel_mm
    affine = np.diag([-px, -px, step_mm, 1.0])
    affine[:3, 3] = [
        h0.center_r + px * (h0.cols - 1) / 2,
        h0.center_a + px * (h0.rows - 1) / 2,
        grid[0],
    ]
    img = nib.Nifti1Image(vol, affine)
    img.header.set_xyzt_units("mm")
    on_grid = sum(1 for z in locs if np.min(np.abs(np.asarray(grid) - z)) < 1e-3)
    info = {
        "source_slices": len(locs),
        "output_slices": len(grid),
        "max_gap_mm": max_gap,
        "source_slices_on_grid": on_grid,
    }
    return img, info


def _get(client: httpx.Client, url: str, budget: list[int], retries: int = 4) -> bytes:
    # The NLM server intermittently answers 403 with an HTML error page under bursts; back off.
    for attempt in range(retries + 1):
        r = client.get(url)
        if r.status_code not in (403, 429, 500, 502, 503) or attempt == retries:
            break
        time.sleep(2.0 * 2**attempt)
    r.raise_for_status()
    budget[0] -= len(r.content)
    if budget[0] < 0:
        raise RuntimeError(f"download cap exceeded at {url}")
    return r.content


def _is_html(path: Path) -> bool:
    return path.read_bytes()[:256].lstrip().lower().startswith((b"<!doctype", b"<html"))


def fetch_vhp(
    ds: Dataset,
    case_id: str,
    out_dir: Path,
    *,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Fetch one selected CT series (headers + images) and write ``<out>/<case>/ct.nii.gz``."""
    sel = CASES[case_id]
    cache = out_dir / ".vhp"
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
        hdr_dir, img_dir = index["radiological/normalCTHeaders"], index["radiological/normalCT"]
        headers = [
            parse_header(
                n[: -len(".fre.txt")],
                cached(f"radiological/normalCTHeaders/{n}", s).decode("latin-1"),
            )
            for n, s in sorted(hdr_dir.items())
            if n.endswith(".fre.txt")
        ]
        chosen = select(headers, sel)
        names = [f"{h.name}.fre.Z" for h in chosen]
        planned = sum(
            img_dir[n] for n in names if not (cache / "radiological/normalCT" / n).exists()
        )
        if planned > budget[0]:
            raise RuntimeError(f"series needs {planned / 1e6:.1f} MB, above the remaining cap")
        kept: list[SliceHeader] = []
        images: list[np.ndarray] = []
        missing: list[str] = []
        for n, h in zip(names, chosen, strict=True):
            try:
                data = cached(f"radiological/normalCT/{n}", img_dir[n])
            except httpx.HTTPStatusError:
                missing.append(h.name)
                continue
            kept.append(h)
            images.append(read_slice(data, h.rows, h.cols))
    img, grid_info = assemble(kept, images, sel.thickness_mm)
    case_dir = out_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.as_closest_canonical(img), case_dir / "ct.nii.gz")
    write_run_record(
        out_dir / f"fetch_{ds.id}_{case_id}.json",
        {
            "step": "fetch",
            "dataset": ds.model_dump(
                include={"id", "version", "licence", "source_url", "citation"}
            ),
            "credit": COURTESY,
            "case": case_id,
            "selection": {
                **sel.__dict__,
                "slices": len(chosen),
                "first": chosen[0].name,
                "last": chosen[-1].name,
            },
            "unavailable_slices": missing,
            "z_resampling": {"method": "linear", "step_mm": sel.thickness_mm, **grid_info},
            "bytes_downloaded": max_bytes - budget[0],
            "max_bytes": max_bytes,
            "inputs": file_entries(
                [
                    cache / "radiological/normalCT" / f"{h.name}.fre.Z"
                    for h in chosen
                    if h.name not in missing
                ],
                cache,
            ),
            "outputs": file_entries([case_dir / "ct.nii.gz"], out_dir),
        },
    )
    return case_dir / "ct.nii.gz"
