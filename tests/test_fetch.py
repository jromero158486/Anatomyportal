from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path

import httpx
import pytest

from anatomy_portal.fetch import (
    NotApprovedError,
    amos_modality,
    case_modality_of,
    fetch_cases,
    l2r_members,
    list_cases,
)
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.registry import LabelMap, load_labelmap, load_registry
from anatomy_portal.remote_zip import DownloadCapExceededError, HTTPRangeFile, extract_members

URL = "https://example.invalid/archive.zip"


def _archive(tmp_path: Path) -> bytes:
    case = write_phantom_case(tmp_path / "src" / "s0001")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("s0001/", "")
        for p in sorted(case.rglob("*.nii.gz")):
            zf.write(p, f"s0001/{p.relative_to(case)}")
        zf.writestr(
            "meta.csv",
            "\ufeffimage_id;split;study_type;pathology\ns0001;train;ct abdomen;no_pathology\n",
        )
    return buf.getvalue()


def _transport(blob: bytes, *, ranges: bool = True) -> tuple[httpx.MockTransport, list[str]]:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        seen.append(rng or "")
        if not ranges or not rng:
            return httpx.Response(200, content=blob)
        start_s, end_s = rng.removeprefix("bytes=").split("-")
        start, end = int(start_s), min(int(end_s), len(blob) - 1)
        return httpx.Response(
            206,
            content=blob[start : end + 1],
            headers={"content-range": f"bytes {start}-{end}/{len(blob)}"},
        )

    return httpx.MockTransport(handler), seen


def _dataset(approved: bool):  # type: ignore[no-untyped-def]
    ds = load_registry().get("totalsegmentator_small_v201")
    return ds.model_copy(update={"download_url": URL, "approved": approved})


def test_range_file_reads_and_caps(tmp_path: Path) -> None:
    blob = bytes(range(256)) * 100
    transport, _ = _transport(blob)
    with httpx.Client(transport=transport) as client:
        f = HTTPRangeFile(URL, client, max_bytes=10_000, block_size=1000)
        assert f.size == len(blob)
        f.seek(300)
        assert f.read(10) == blob[300:310]
        f.seek(-5, io.SEEK_END)
        assert f.read() == blob[-5:]
        with pytest.raises(DownloadCapExceededError):
            f.seek(0)
            f.read(20_000)


def test_server_without_ranges_is_rejected() -> None:
    transport, _ = _transport(b"x" * 100, ranges=False)
    with httpx.Client(transport=transport) as client, pytest.raises(RuntimeError):
        HTTPRangeFile(URL, client, max_bytes=1000)


def test_list_cases_reads_meta(tmp_path: Path) -> None:
    transport, _ = _transport(_archive(tmp_path))
    cases = list_cases(_dataset(False), transport=transport)
    assert [c.case_id for c in cases] == ["s0001"]
    assert cases[0].meta["study_type"] == "ct abdomen"
    assert cases[0].compressed_bytes > 0


def test_fetch_requires_approval(tmp_path: Path) -> None:
    transport, seen = _transport(_archive(tmp_path))
    with pytest.raises(NotApprovedError):
        fetch_cases(
            _dataset(False),
            ["s0001"],
            load_labelmap(),
            tmp_path / "out",
            max_bytes=10**9,
            transport=transport,
        )
    assert seen == []


def test_fetch_selected_labels_only(tmp_path: Path) -> None:
    transport, _ = _transport(_archive(tmp_path))
    lm = LabelMap.model_validate(
        {
            "name": "two",
            "labels": [
                {"id": 1, "name": "liver", "color": "#000000"},
                {"id": 2, "name": "spleen", "color": "#ffffff"},
            ],
        }
    )
    out = tmp_path / "out"
    written = fetch_cases(_dataset(True), ["s0001"], lm, out, max_bytes=10**9, transport=transport)
    names = sorted(p.relative_to(out).as_posix() for p in written)
    assert names == [
        "meta.csv",
        "s0001/ct.nii.gz",
        "s0001/segmentations/liver.nii.gz",
        "s0001/segmentations/spleen.nii.gz",
    ]
    record = json.loads((out / "fetch_totalsegmentator_small_v201.json").read_text())
    assert record["bytes_downloaded"] <= 10**9
    assert record["dataset"]["licence"] == "CC-BY-4.0"


def test_fetch_respects_cap(tmp_path: Path) -> None:
    blob = _archive(tmp_path)
    transport, _ = _transport(blob)
    with pytest.raises((RuntimeError, DownloadCapExceededError)):
        fetch_cases(
            _dataset(True),
            ["s0001"],
            load_labelmap(),
            tmp_path / "out",
            max_bytes=len(blob) // 4,
            transport=transport,
        )


def test_fetch_unknown_case(tmp_path: Path) -> None:
    transport, _ = _transport(_archive(tmp_path))
    with pytest.raises(KeyError):
        fetch_cases(
            _dataset(True),
            ["s9999"],
            load_labelmap(),
            tmp_path / "out",
            max_bytes=10**9,
            transport=transport,
        )


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with zipfile.ZipFile(buf) as zf, pytest.raises(ValueError):
        extract_members(zf, ["../evil.txt"], tmp_path / "out")


def test_registry_entries_are_unapproved_by_default() -> None:
    reg = load_registry()
    assert {d.id for d in reg.datasets} >= {"totalsegmentator_small_v201", "visible_human_male"}
    assert not reg.get("msd_task09_spleen").approved
    assert reg.get("visible_human_male").approved  # owner-approved subset, NLM terms


def test_labelmap_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        LabelMap.model_validate(
            {
                "name": "x",
                "labels": [
                    {"id": 1, "name": "a", "color": "#000000"},
                    {"id": 1, "name": "b", "color": "#000000"},
                ],
            }
        )


def test_range_file_reuses_buffered_prefix() -> None:
    blob = bytes(range(256)) * 100
    transport, seen = _transport(blob)
    with httpx.Client(transport=transport) as client:
        f = HTTPRangeFile(URL, client, max_bytes=10_000, block_size=1000)
        assert f.read(900) == blob[:900]
        assert f.read(300) == blob[900:1200]
    assert seen[-1] == "bytes=1000-1999"
    assert f.bytes_downloaded == 1 + 2000


def test_extract_small_members_downloads_archive_once(tmp_path: Path) -> None:
    rng = random.Random(0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(40):
            zf.writestr(f"case/m{i:02d}.bin", rng.randbytes(5000))
    blob = buf.getvalue()
    transport, _ = _transport(blob)
    with httpx.Client(transport=transport) as client:
        raw = HTTPRangeFile(URL, client, max_bytes=10**7)
        with zipfile.ZipFile(raw) as zf:
            names = sorted(zf.namelist(), reverse=True)
            extract_members(zf, names, tmp_path / "out")
    assert raw.bytes_downloaded < 1.05 * len(blob)  # archive once + central directory
    assert len(list((tmp_path / "out" / "case").iterdir())) == 40


def _amos_archive(tmp_path: Path) -> bytes:
    import nibabel as nib
    import numpy as np

    case = write_phantom_case(tmp_path / "src" / "amos")
    ct = nib.load(str(case / "ct.nii.gz"))
    lab = np.zeros(ct.shape, dtype=np.uint8)
    for value, name in ((6, "liver"), (1, "spleen")):
        lab[np.asarray(nib.load(str(case / "segmentations" / f"{name}.nii.gz")).dataobj) > 0] = (
            value
        )
    lab[0, 0, 0] = 15  # prostate/uterus: not in abdomen.yaml
    lab_path = tmp_path / "lab.nii.gz"
    nib.save(nib.Nifti1Image(lab, ct.affine), str(lab_path))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(case / "ct.nii.gz", "amos22/imagesVa/amos_0008.nii.gz")
        zf.write(lab_path, "amos22/labelsVa/amos_0008.nii.gz")
        zf.write(case / "ct.nii.gz", "amos22/imagesVa/amos_0540.nii.gz")
        zf.write(lab_path, "amos22/labelsVa/amos_0540.nii.gz")
        zf.write(case / "ct.nii.gz", "amos22/imagesTs/amos_0002.nii.gz")
        zf.writestr("__MACOSX/amos22/labelsVa/._amos_0008.nii.gz", "x")
    return buf.getvalue()


def _amos(approved: bool):  # type: ignore[no-untyped-def]
    ds = load_registry().get("amos22")
    return ds.model_copy(update={"download_url": URL, "approved": approved})


def test_amos_registry_entry_is_manual_ct_only() -> None:
    ds = load_registry().get("amos22")
    assert ds.reference == "manual" and ds.approved
    assert all(amos_modality(c) == "CT" for c in ds.default_cases)
    assert ds.licence == "CC-BY-SA-4.0"
    assert set(ds.label_names.values()) <= set(load_labelmap("abdomen").names())


def test_amos_lists_labelled_cases_only(tmp_path: Path) -> None:
    transport, _ = _transport(_amos_archive(tmp_path))
    cases = {c.case_id: c.meta for c in list_cases(_amos(False), transport=transport)}
    assert cases == {
        "amos_0008": {"split": "val", "study_type": "CT"},
        "amos_0540": {"split": "val", "study_type": "MRI"},
    }


def test_amos_fetch_splits_labels_into_masks(tmp_path: Path) -> None:
    import nibabel as nib
    import numpy as np

    transport, _ = _transport(_amos_archive(tmp_path))
    out = tmp_path / "out"
    lm = load_labelmap("abdomen")
    with pytest.raises(NotApprovedError):
        fetch_cases(_amos(False), ["amos_0008"], lm, out, max_bytes=10**9, transport=transport)
    mr = fetch_cases(
        _amos(True), ["amos_0540"], lm, tmp_path / "mr", max_bytes=10**9, transport=transport
    )
    assert tmp_path / "mr" / "amos_0540" / "ct.nii.gz" in mr
    record = json.loads((tmp_path / "mr" / "fetch_amos22.json").read_text())
    assert record["modalities"] == {"amos_0540": "MRI"} and record["previous_fetches"] == []
    fetch_cases(
        _amos(True), ["amos_0008"], lm, tmp_path / "mr", max_bytes=10**9, transport=transport
    )
    again = json.loads((tmp_path / "mr" / "fetch_amos22.json").read_text())
    assert again["cases"] == ["amos_0008"]
    assert [r["cases"] for r in again["previous_fetches"]] == [["amos_0540"]]
    written = fetch_cases(_amos(True), ["amos_0008"], lm, out, max_bytes=10**9, transport=transport)
    names = sorted(p.relative_to(out).as_posix() for p in written)
    assert names[0] == "amos_0008/ct.nii.gz"
    assert len(names) == 1 + 14 and "amos_0008/segmentations/spleen.nii.gz" in names
    src = tmp_path / "src" / "amos" / "segmentations"
    liver = np.asarray(nib.load(str(out / "amos_0008/segmentations/liver.nii.gz")).dataobj)
    assert np.array_equal(liver > 0, np.asarray(nib.load(str(src / "liver.nii.gz")).dataobj) > 0)
    stomach = np.asarray(nib.load(str(out / "amos_0008/segmentations/stomach.nii.gz")).dataobj)
    assert not stomach.any()
    assert not (out / ".staging").exists()


def _l2r_zip(tmp_path: Path) -> Path:
    import nibabel as nib
    import numpy as np

    case = write_phantom_case(tmp_path / "src" / "l2r")
    ct = nib.load(str(case / "ct.nii.gz"))
    lab = np.zeros(ct.shape, dtype=np.int16)
    for value, name in ((1, "liver"), (2, "spleen")):
        lab[np.asarray(nib.load(str(case / "segmentations" / f"{name}.nii.gz")).dataobj) > 0] = (
            value
        )
    lab_path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(lab, ct.affine), str(lab_path))
    path = tmp_path / "L2R_Task1_MRCT_Train.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for mod in ("CT", "MR"):
            zf.write(case / "ct.nii.gz", f"Train/img0002_tcia_{mod}.nii.gz")
            zf.write(lab_path, f"Train/seg0002_tcia_{mod}.nii.gz")
        zf.write(case / "ct.nii.gz", "Train/img0004_tcia_CT.nii.gz")  # no label: skipped
        zf.writestr("Train/._img0002_tcia_CT.nii.gz", "x")
    return path


def test_l2r_registry_entry_is_paired_and_manual() -> None:
    ds = load_registry().get("learn2reg_abdomen_mrct")
    assert ds.reference == "manual" and ds.approved and not ds.redistributable
    subjects: dict[str, set[str | None]] = {}
    for c in ds.default_cases:
        subjects.setdefault(c.rsplit("_", 1)[0], set()).add(case_modality_of(ds, c))
    assert len(subjects) == 8 and all(m == {"CT", "MRI"} for m in subjects.values())
    assert set(ds.label_names.values()) <= set(load_labelmap("abdomen").names())


def test_l2r_fetch_from_local_zip(tmp_path: Path) -> None:
    import hashlib

    path = _l2r_zip(tmp_path)
    with zipfile.ZipFile(path) as zf:
        assert set(l2r_members(set(zf.namelist()))) == {"l2r_0002_ct", "l2r_0002_mr"}
    blob = path.read_bytes()
    ds = (
        load_registry()
        .get("learn2reg_abdomen_mrct")
        .model_copy(
            update={"archive_bytes": len(blob), "archive_sha256": hashlib.sha256(blob).hexdigest()}
        )
    )
    out = tmp_path / "out"
    lm = load_labelmap("abdomen")
    fetch_cases(ds, ["l2r_0002_ct", "l2r_0002_mr"], lm, out, max_bytes=0, local_zip=path)
    for c in ("l2r_0002_ct", "l2r_0002_mr"):
        assert (out / c / "ct.nii.gz").exists()
        assert (out / c / "segmentations" / "liver.nii.gz").exists()
    rec = json.loads((out / "fetch_learn2reg_abdomen_mrct.json").read_text())
    assert rec["modalities"] == {"l2r_0002_ct": "CT", "l2r_0002_mr": "MRI"}
    assert rec["subjects"] == {"l2r_0002_ct": "l2r_0002", "l2r_0002_mr": "l2r_0002"}
    assert rec["bytes_downloaded"] == 0 and rec["local_archive"]["sha256"] == ds.archive_sha256
    bad = ds.model_copy(update={"archive_sha256": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        fetch_cases(bad, ["l2r_0002_ct"], lm, tmp_path / "bad", max_bytes=0, local_zip=path)
