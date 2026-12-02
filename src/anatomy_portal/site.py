"""Export a static, API-free copy of the viewer for public hosting (licence-gated)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import REPO_ROOT, load_registry
from anatomy_portal.segment import list_predictions
from anatomy_portal.server import FILES, case_payload, case_summary, list_case_ids

NOT_CURRENT = (
    "Derived data (reoriented, resampled to an isotropic grid, model pseudo-labels); "
    "it may not reflect the most current version of the source dataset."
)


class ExportError(RuntimeError):
    pass


def _dataset_of(case_dir: Path) -> str | None:
    rec = case_dir / "run_record.json"
    source = json.loads(rec.read_text()).get("source") if rec.exists() else None
    return str(source["dataset"]) if source and source.get("dataset") else None


def export_static(
    data_dir: Path,
    out: Path,
    web_dist: Path,
    *,
    cases: list[str] | None = None,
    eval_root: Path | None = None,
) -> dict[str, Any]:
    """Copy the static web build plus JSON/NIfTI/mesh files of redistributable cases into ``out``.

    Cases whose source dataset is not marked ``redistributable`` in the registry are refused;
    cases without a source dataset must be synthetic (the phantom).
    """
    if not (web_dist / "index.html").exists():
        raise ExportError(f"{web_dist} has no index.html; run `npm run build:static` first")
    out = out.resolve()
    for protected in (data_dir.resolve(), web_dist.resolve(), REPO_ROOT.resolve()):
        if out == protected or protected.is_relative_to(out):
            raise ExportError(f"unsafe output directory: {out}")
    if out.is_relative_to(data_dir.resolve()) or out.is_relative_to(web_dist.resolve()):
        raise ExportError("output must be outside the input data and web build directories")
    if out.exists() and any(out.iterdir()) and not (out / "export.json").is_file():
        raise ExportError(f"{out} is not a previous static export; choose an empty directory")
    registry = load_registry()
    eval_root = eval_root or data_dir.parent / "evaluations"
    ids = cases or list_case_ids(data_dir)
    available = set(list_case_ids(data_dir))
    if not ids or any(cid not in available for cid in ids):
        raise ExportError("select existing processed cases to export")
    notices: dict[str, dict[str, Any]] = {}
    for cid in ids:
        ds_id = _dataset_of(data_dir / cid)
        if ds_id is None:
            if cid != "phantom":
                raise ExportError(f"{cid}: no source dataset recorded; refusing to publish")
            continue
        ds = registry.get(ds_id)
        if not ds.redistributable:
            raise ExportError(f"{cid}: dataset {ds.id} ({ds.licence}) is not redistributable")
        notices[ds.id] = {
            "title": ds.title,
            "version": ds.version,
            "licence": ds.licence,
            "licence_url": ds.licence_url,
            "source_url": ds.source_url,
            "citation": ds.citation,
            "credit": ds.credit or None,
        }
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(web_dist, out)
    api = out / "api" / "cases"
    api.mkdir(parents=True)
    written: list[Path] = []
    for cid in ids:
        d = data_dir / cid
        (api / f"{cid}.json").write_text(json.dumps(case_payload(d, eval_root, f"api/cases/{cid}")))
        for name in sorted(FILES):
            if (d / name).exists():
                dst = api / cid / "files" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                written.append(Path(shutil.copy2(d / name, dst)))
        for img in sorted((d / "cryo").glob("*.webp")) if (d / "cryo.json").exists() else []:
            dst = api / cid / "cryo" / img.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            written.append(Path(shutil.copy2(img, dst)))
        for p in list_predictions(d):
            src = d / "predictions" / p["id"] / "labels.nii.gz"
            dst = api / cid / "predictions" / p["id"] / "labels.nii.gz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            written.append(Path(shutil.copy2(src, dst)))
    (out / "api" / "cases.json").write_text(json.dumps([case_summary(data_dir / c) for c in ids]))
    lines = ["Data notices", "", "Intended for anatomy study and research; not for diagnosis.", ""]
    for n in notices.values():
        lines += [
            f"{n['title']} ({n['version']})",
            "",
            *([f"{n['credit']}.", ""] if n["credit"] else []),
            f"Licence / terms: {n['licence']} ({n['licence_url']})",
            f"Source: {n['source_url']}",
            f"Citation: {n['citation']}",
            NOT_CURRENT,
            "The data providers do not endorse this project.",
            "",
        ]
    (out / "NOTICE.txt").write_text("\n".join(lines), encoding="utf-8")
    record: dict[str, Any] = {
        "step": "export-static",
        "cases": ids,
        "datasets": notices,
        "outputs": file_entries(written, out),
    }
    write_run_record(out / "export.json", record)
    return record
