"""Download selected cases of an approved dataset, enforcing a byte cap."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import nibabel as nib
import numpy as np

from anatomy_portal.io import load_nifti
from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import Dataset, LabelMap
from anatomy_portal.remote_zip import HTTPRangeFile, extract_members, open_remote_zip

META_MEMBER = "meta.csv"
LISTING_CAP_BYTES = 10_000_000


class NotApprovedError(RuntimeError):
    pass


@dataclass(frozen=True)
class CaseInfo:
    case_id: str
    compressed_bytes: int
    meta: dict[str, str]


LAYOUTS = ("totalsegmentator_v2", "amos22", "learn2reg_mrct")
L2R_IMAGE = re.compile(r"^Train/img(\d{4})_tcia_(CT|MR)\.nii\.gz$")
AMOS_MRI_FROM = 500


def _require_layout(ds: Dataset) -> None:
    if ds.layout not in LAYOUTS:
        raise NotImplementedError(f"partial fetch is implemented for {LAYOUTS}, not {ds.layout}")


def amos_members(names: set[str]) -> dict[str, tuple[str, str]]:
    """Labelled AMOS cases: case id -> (image member, label member)."""
    out: dict[str, tuple[str, str]] = {}
    for n in names:
        parts = n.split("/")
        if len(parts) != 3 or parts[1] not in ("labelsTr", "labelsVa"):
            continue
        if not parts[2].startswith("amos_") or not parts[2].endswith(".nii.gz"):
            continue
        img = f"{parts[0]}/images{parts[1].removeprefix('labels')}/{parts[2]}"
        if img in names:
            out[parts[2].removesuffix(".nii.gz")] = (img, n)
    return out


def amos_modality(case_id: str) -> str:
    return "MRI" if int(case_id.rsplit("_", 1)[-1]) >= AMOS_MRI_FROM else "CT"


def l2r_members(names: set[str]) -> dict[str, tuple[str, str]]:
    """Learn2Reg Abdomen MR-CT: ``l2r_0002_ct`` / ``l2r_0002_mr`` -> (image, label) members."""
    out: dict[str, tuple[str, str]] = {}
    for n in names:
        if (m := L2R_IMAGE.match(n)) and (seg := n.replace("/img", "/seg", 1)) in names:
            out[f"l2r_{m[1]}_{m[2].lower()}"] = (n, seg)
    return out


def case_modality_of(ds: Dataset, case_id: str) -> str | None:
    """Modality implied by a dataset's case id, if the layout encodes it."""
    if ds.layout == "amos22":
        return amos_modality(case_id)
    if ds.layout == "learn2reg_mrct":
        return "MRI" if case_id.endswith("_mr") else "CT"
    return None


def case_subject_of(ds: Dataset, case_id: str) -> str | None:
    """Patient id shared by cases of the same subject (CT and MR of one patient)."""
    return case_id.rsplit("_", 1)[0] if ds.layout == "learn2reg_mrct" else None


def _labelmap_members(ds: Dataset, names: set[str]) -> dict[str, tuple[str, str]]:
    """Single-labelmap layouts: case id -> (image, label) members; empty for per-organ masks."""
    if ds.layout == "amos22":
        return amos_members(names)
    if ds.layout == "learn2reg_mrct":
        return l2r_members(names)
    return {}


def split_labelmap(
    label_path: Path, out_dir: Path, label_names: dict[int, str], labelmap: LabelMap
) -> list[Path]:
    """Write one binary mask per mapped label value (TotalSegmentator layout)."""
    img = load_nifti(label_path)
    data = np.asarray(img.dataobj)
    seg = out_dir / "segmentations"
    seg.mkdir(parents=True, exist_ok=True)
    wanted = set(labelmap.names())
    written = []
    for value, name in sorted(label_names.items()):
        if name not in wanted:
            continue
        mask = nib.Nifti1Image((data == value).astype(np.uint8), img.affine)
        mask.header.set_xyzt_units("mm")
        nib.save(mask, str(seg / f"{name}.nii.gz"))
        written.append(seg / f"{name}.nii.gz")
    return written


def _read_meta(raw: bytes) -> dict[str, dict[str, str]]:
    text = raw.decode("utf-8-sig")
    return {r["image_id"]: r for r in csv.DictReader(io.StringIO(text), delimiter=";")}


def list_cases(ds: Dataset, *, transport: httpx.BaseTransport | None = None) -> list[CaseInfo]:
    """Read only the ZIP central directory and meta.csv (metadata, a few MB)."""
    _require_layout(ds)
    with open_remote_zip(ds.download_url, max_bytes=LISTING_CAP_BYTES, transport=transport) as (
        zf,
        _,
    ):
        if ds.layout == "amos22":
            members = amos_members(set(zf.namelist()))
            return [
                CaseInfo(
                    c,
                    zf.getinfo(img).compress_size + zf.getinfo(lab).compress_size,
                    {
                        "split": "train" if "/labelsTr/" in lab else "val",
                        "study_type": amos_modality(c),
                    },
                )
                for c, (img, lab) in sorted(members.items())
            ]
        sizes: dict[str, int] = {}
        for info in zf.infolist():
            top = info.filename.split("/", 1)[0]
            if "/" in info.filename:
                sizes[top] = sizes.get(top, 0) + info.compress_size
        meta = _read_meta(zf.read(META_MEMBER)) if META_MEMBER in zf.namelist() else {}
    return [CaseInfo(c, sizes[c], meta.get(c, {})) for c in sorted(sizes)]


def _labelmap_to_case_layout(
    ds: Dataset,
    case_ids: list[str],
    members: dict[str, tuple[str, str]],
    labelmap: LabelMap,
    out_dir: Path,
) -> list[Path]:
    staging = out_dir / ".staging"
    written: list[Path] = []
    for case in case_ids:
        img, lab = (staging / m for m in members[case])
        (out_dir / case).mkdir(parents=True, exist_ok=True)
        shutil.move(img, out_dir / case / "ct.nii.gz")
        written.append(out_dir / case / "ct.nii.gz")
        written += split_labelmap(lab, out_dir / case, ds.label_names, labelmap)
    shutil.rmtree(staging)
    return written


def _previous_fetches(path: Path) -> list[dict[str, object]]:
    """Earlier fetch records into the same directory, so a second fetch does not erase them."""
    if not path.exists():
        return []
    rec = json.loads(path.read_text(encoding="utf-8"))
    return [*rec.pop("previous_fetches", []), rec]


class _LocalArchive:
    bytes_downloaded = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _open_archive(
    ds: Dataset,
    local_zip: Path | None,
    max_bytes: int,
    transport: httpx.BaseTransport | None,
) -> Iterator[tuple[zipfile.ZipFile, HTTPRangeFile | _LocalArchive]]:
    """The dataset archive over HTTP ranges, or a local copy checked against the registry."""
    if local_zip is None:
        with open_remote_zip(ds.download_url, max_bytes=max_bytes, transport=transport) as pair:
            yield pair
        return
    size = local_zip.stat().st_size
    if size != ds.archive_bytes:
        raise ValueError(f"{local_zip} is {size} B, registry says {ds.archive_bytes} B")
    if ds.archive_sha256 and sha256_file(local_zip) != ds.archive_sha256:
        raise ValueError(f"{local_zip} does not match the registry sha256")
    with zipfile.ZipFile(local_zip) as zf:
        yield zf, _LocalArchive()


def fetch_cases(
    ds: Dataset,
    case_ids: list[str],
    labelmap: LabelMap,
    out_dir: Path,
    *,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
    local_zip: Path | None = None,
) -> list[Path]:
    if not ds.approved:
        raise NotApprovedError(
            f"{ds.id} is not approved for download; set approved: true in configs/datasets.yaml "
            "only after the project owner approves it"
        )
    _require_layout(ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    with _open_archive(ds, local_zip, max_bytes, transport) as (zf, raw):
        names = set(zf.namelist())
        wanted: list[str] = []
        amos = _labelmap_members(ds, names)
        for case in case_ids if amos else []:
            if case not in amos:
                raise KeyError(f"case {case!r} not found among labelled cases")
            wanted += amos[case]
        for case in [] if amos else case_ids:
            ct = f"{case}/ct.nii.gz"
            if ct not in names:
                raise KeyError(f"case {case!r} not found in archive")
            wanted.append(ct)
            wanted += [
                m for n in labelmap.names() if (m := f"{case}/segmentations/{n}.nii.gz") in names
            ]
        if META_MEMBER in names and not amos:
            wanted.append(META_MEMBER)
        planned = sum(zf.getinfo(n).compress_size for n in wanted)
        if local_zip is None and raw.bytes_downloaded + planned > max_bytes:
            raise RuntimeError(
                f"selected members need {planned / 1e6:.1f} MB, "
                f"above the {max_bytes / 1e6:.1f} MB cap"
            )
        written = extract_members(zf, wanted, out_dir / ".staging" if amos else out_dir)
        downloaded = raw.bytes_downloaded
    if amos:
        written = _labelmap_to_case_layout(ds, case_ids, amos, labelmap, out_dir)
    record_path = out_dir / f"fetch_{ds.id}.json"
    write_run_record(
        record_path,
        {
            "step": "fetch",
            "previous_fetches": _previous_fetches(record_path),
            "dataset": ds.model_dump(
                include={"id", "version", "licence", "source_url", "citation"}
            ),
            "cases": case_ids,
            "modalities": {c: mod for c in case_ids if (mod := case_modality_of(ds, c))},
            "subjects": {c: s for c in case_ids if (s := case_subject_of(ds, c))},
            "local_archive": (
                None
                if local_zip is None
                else {
                    "name": local_zip.name,
                    "bytes": ds.archive_bytes,
                    "sha256": sha256_file(local_zip),
                }
            ),
            "labelmap": labelmap.name,
            "max_bytes": max_bytes,
            "bytes_downloaded": downloaded,
            "outputs": file_entries(written, out_dir),
        },
    )
    return written
