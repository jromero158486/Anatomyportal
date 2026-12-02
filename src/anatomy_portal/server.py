"""FastAPI server for processed cases (and, optionally, the built web viewer)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from anatomy_portal.annotations import (
    AnnotationError,
    AnnotationMeta,
    list_annotations,
    save_annotation,
)
from anatomy_portal.evaluate import case_evaluations
from anatomy_portal.preprocess import case_modality, display_window
from anatomy_portal.registry import load_registry
from anatomy_portal.segment import MODEL_ID, list_predictions

CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
FILES = {"ct.nii.gz", "labels.nii.gz", "meshes.bin.gz"}
MAX_UPLOAD = 64 * 1024 * 1024
DISCLAIMER = "This viewer is for anatomy study, not for diagnosis."


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _attribution(source: dict[str, Any]) -> dict[str, Any] | None:
    ds_id = source.get("dataset")
    if not ds_id:
        return None
    try:
        ds = load_registry().get(str(ds_id))
    except KeyError:
        return {"dataset": ds_id}
    return {
        "dataset": ds.id,
        "title": ds.title,
        "licence": ds.licence,
        "licence_url": ds.licence_url,
        "source_url": ds.source_url,
        "citation": ds.citation,
        "credit": ds.credit or None,
        "case": source.get("case"),
    }


def list_case_ids(data_dir: Path) -> list[str]:
    return [
        d.name
        for d in sorted(p for p in data_dir.iterdir() if (p / "labels.json").exists())
        if CASE_ID.match(d.name)
    ]


def case_subject(d: Path) -> str | None:
    source = (_read_json(d / "run_record.json") or {}).get("source") or {}
    return source.get("subject")


def case_summary(d: Path) -> dict[str, Any]:
    labels = _read_json(d / "labels.json")["labels"]
    return {
        "id": d.name,
        "modality": case_modality(d),
        "subject": case_subject(d),
        "structures": sum(1 for lbl in labels if lbl["status"] == "present"),
        "meshes": (d / "meshes.json").exists(),
    }


CRYO_FILE = re.compile(r"^[a-z0-9_]+\.webp$")


def cryo_payload(d: Path, prefix: str) -> dict[str, Any] | None:
    data = _read_json(d / "cryo.json")
    if not data:
        return None
    slices = [
        {**s, "file": f"{prefix}/cryo/{s['name']}.webp"}
        for s in data["slices"]
        if (d / "cryo" / f"{s['name']}.webp").exists()
    ]
    return {k: v for k, v in data.items() if k != "rejected"} | {"slices": slices}


def case_payload(d: Path, eval_root: Path, prefix: str) -> dict[str, Any]:
    """Build case metadata with file URLs relative to ``prefix``."""
    record = _read_json(d / "run_record.json") or {}
    return {
        "id": d.name,
        "modality": case_modality(d),
        "subject": case_subject(d),
        "display_window": display_window(d),
        "disclaimer": DISCLAIMER,
        "labels": _read_json(d / "labels.json")["labels"],
        "meshes": _read_json(d / "meshes.json"),
        "attribution": _attribution(record.get("source") or {}),
        "files": {name: f"{prefix}/files/{name}" for name in sorted(FILES)},
        "predictions": [
            {**p, "file": f"{prefix}/predictions/{p['id']}/labels.nii.gz"}
            for p in list_predictions(d)
        ],
        "evaluations": case_evaluations(eval_root, d.name),
        "cryo": cryo_payload(d, prefix),
    }


def create_app(
    data_dir: Path, web_dist: Path | None = None, eval_dir: Path | None = None
) -> FastAPI:
    app = FastAPI(title="Anatomy Portal", description=DISCLAIMER)
    eval_root = eval_dir or data_dir.parent / "evaluations"

    def case_dir(case_id: str) -> Path:
        d = data_dir / case_id
        if not CASE_ID.match(case_id) or not (d / "labels.json").exists():
            raise HTTPException(404, f"unknown case {case_id!r}")
        return d

    @app.get("/api/cases")
    def cases() -> list[dict[str, Any]]:
        return [case_summary(data_dir / c) for c in list_case_ids(data_dir)]

    @app.get("/api/cases/{case_id}")
    def case(case_id: str) -> dict[str, Any]:
        return case_payload(case_dir(case_id), eval_root, f"/api/cases/{case_id}")

    @app.get("/api/cases/{case_id}/files/{name}")
    def case_file(case_id: str, name: str) -> FileResponse:
        path = case_dir(case_id) / name
        if name not in FILES or not path.exists():
            raise HTTPException(404, f"no file {name!r}")
        return FileResponse(path, media_type="application/octet-stream")

    @app.get("/api/cases/{case_id}/cryo/{name}")
    def cryo_file(case_id: str, name: str) -> FileResponse:
        path = case_dir(case_id) / "cryo" / name
        if not CRYO_FILE.match(name) or not path.exists():
            raise HTTPException(404, f"no cryosection {name!r}")
        return FileResponse(path, media_type="image/webp")

    @app.get("/api/cases/{case_id}/predictions/{model_id}/labels.nii.gz")
    def prediction_file(case_id: str, model_id: str) -> FileResponse:
        path = case_dir(case_id) / "predictions" / model_id / "labels.nii.gz"
        if not MODEL_ID.match(model_id) or not path.exists():
            raise HTTPException(404, f"no prediction {model_id!r}")
        return FileResponse(path, media_type="application/octet-stream")

    @app.get("/api/cases/{case_id}/annotations")
    def annotations(case_id: str) -> list[dict[str, Any]]:
        return list_annotations(case_dir(case_id))

    @app.post("/api/cases/{case_id}/annotations", status_code=201)
    async def add_annotation(
        case_id: str, request: Request, x_annotation: str = Header(..., max_length=16_384)
    ) -> dict[str, Any]:
        d = case_dir(case_id)
        try:
            meta = AnnotationMeta.model_validate_json(x_annotation)
        except ValidationError as e:
            raise HTTPException(422, f"bad X-Annotation header: {e.errors()[0]['msg']}") from e
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_UPLOAD:
                raise HTTPException(413, "annotation payload too large")
        try:
            return save_annotation(d, bytes(body), meta)
        except AnnotationError as e:
            raise HTTPException(422, str(e)) from e

    if web_dist and (web_dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="web")
    return app
