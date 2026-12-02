"""A cached, versioned real CT case for the public demo."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from anatomy_portal.fetch import fetch_cases
from anatomy_portal.mesh import build_meshes
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.provenance import file_entries, sha256_file
from anatomy_portal.registry import CONFIG_DIR, load_labelmap, load_registry

CASE = "s1233"
DATASET = "totalsegmentator_small_v201"
VERSION = 1
SPACING_MM = 2.0
OUTPUTS = (
    "ct.nii.gz",
    "labels.nii.gz",
    "labels.json",
    "meshes.bin.gz",
    "meshes.json",
    "run_record.json",
    "validation.json",
    "mesh_record.json",
)


def read_record(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def outputs_valid(record: dict[str, Any], root: Path) -> bool:
    outputs = record.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        return False
    try:
        for item in outputs:
            path = (root / item["path"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                return False
            if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
                return False
    except (OSError, KeyError, TypeError):
        return False
    return True


def prepare_demo(data_dir: Path) -> dict[str, Any]:
    ds = load_registry().get(DATASET)
    labelmap = load_labelmap("abdomen")
    source = {
        "dataset": ds.id,
        "version": ds.version,
        "case": CASE,
        "url": ds.download_url,
        "labelmap_sha256": sha256_file(CONFIG_DIR / "labelmaps" / "abdomen.yaml"),
    }
    recipe = {"version": VERSION, "source": source, "spacing_mm": SPACING_MM}
    marker = data_dir / "demo.json"
    processed = data_dir / "processed"
    record = read_record(marker)
    if record.get("recipe") != recipe or not outputs_valid(record, processed):
        raw_root = data_dir / "raw" / ds.id
        raw_marker = raw_root / "demo-source.json"
        cached = read_record(raw_marker)
        if cached.get("source") != source or not outputs_valid(cached, raw_root):
            print(f"Downloading {CASE} CT and masks (150 MB cap)...", flush=True)
            written = fetch_cases(ds, [CASE], labelmap, raw_root, max_bytes=150_000_000)
            raw_marker.write_text(
                json.dumps(
                    {
                        "source": source,
                        "outputs": file_entries(written, raw_root),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            print("Verified cached source data.", flush=True)
        case_dir = processed / CASE
        print(f"Preparing {SPACING_MM:g} mm CT and organ meshes...", flush=True)
        result = preprocess_case(
            raw_root / CASE,
            case_dir,
            labelmap,
            spacing_mm=SPACING_MM,
            source={"dataset": ds.id, "case": CASE, "licence": ds.licence},
        )
        if not result.report.ok:
            raise RuntimeError(f"Case validation failed; see {case_dir / 'validation.json'}")
        build_meshes(case_dir)
        record = {
            "recipe": recipe,
            "licence": ds.licence,
            "citation": ds.citation,
            "outputs": file_entries([case_dir / name for name in OUTPUTS], processed),
        }
        marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    else:
        print("Verified cached demo data.", flush=True)
    package = data_dir / "packages" / f"anatomy-demo-v{VERSION}-{CASE}.zip"
    package_marker = package.with_suffix(".json")
    cached_package = read_record(package_marker)
    if cached_package.get("demo") != record or not outputs_valid(cached_package, package.parent):
        package.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_STORED) as archive:
            for item in record["outputs"]:
                archive.write(processed / item["path"], item["path"])
            archive.writestr("demo.json", json.dumps(record, indent=2))
            archive.writestr(
                "NOTICE.txt",
                f"{ds.title}\n{ds.licence}: {ds.licence_url}\n"
                f"{ds.citation}\nSource: {ds.source_url}\n"
                "Derived data; providers do not endorse this project.\n",
            )
        package_marker.write_text(
            json.dumps(
                {
                    "demo": record,
                    "outputs": file_entries([package], package.parent),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    size = sum(item["bytes"] for item in record["outputs"])
    print(f"Demo ready: {size / 1e6:.1f} MB. Package: {package}", flush=True)
    return record
