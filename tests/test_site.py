from __future__ import annotations

import json
from pathlib import Path

import pytest

from anatomy_portal.mesh import build_meshes
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap
from anatomy_portal.site import ExportError, export_static


def _cases(tmp_path: Path) -> tuple[Path, Path]:
    raw = write_phantom_case(tmp_path / "raw")
    cases = tmp_path / "cases"
    lm = load_labelmap("abdomen")
    preprocess_case(raw, cases / "phantom", lm)
    preprocess_case(raw, cases / "vhp_x", lm, source={"dataset": "visible_human_male", "case": "x"})
    build_meshes(cases / "phantom")
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html>")
    return cases, web


def test_export_static_layout_and_notices(tmp_path: Path) -> None:
    cases, web = _cases(tmp_path)
    rec = export_static(cases, tmp_path / "site", web, eval_root=tmp_path / "none")
    site = tmp_path / "site"
    assert [c["id"] for c in json.loads((site / "api/cases.json").read_text())] == [
        "phantom",
        "vhp_x",
    ]
    d = json.loads((site / "api/cases/vhp_x.json").read_text())
    assert d["files"]["ct.nii.gz"] == "api/cases/vhp_x/files/ct.nii.gz"
    assert (site / d["files"]["ct.nii.gz"]).exists()
    assert d["attribution"]["credit"] == "Courtesy of the U.S. National Library of Medicine"
    notice = (site / "NOTICE.txt").read_text()
    assert "Courtesy of the U.S. National Library of Medicine" in notice
    assert "may not reflect the most current version" in notice and "do not endorse" in notice
    assert rec["cases"] == ["phantom", "vhp_x"] and (site / "export.json").exists()
    export_static(cases, site, web, cases=["phantom"])
    assert json.loads((site / "export.json").read_text())["cases"] == ["phantom"]


def test_export_refuses_unknown_or_restricted(tmp_path: Path) -> None:
    cases, web = _cases(tmp_path)
    raw = write_phantom_case(tmp_path / "raw2")
    preprocess_case(raw, cases / "anon", load_labelmap("abdomen"))
    with pytest.raises(ExportError, match="no source dataset"):
        export_static(cases, tmp_path / "s", web, cases=["anon"])
    src = {"dataset": "msd_task09_spleen", "case": "y"}
    preprocess_case(raw, cases / "msd", load_labelmap("abdomen"), source=src)
    with pytest.raises(ExportError, match="not redistributable"):
        export_static(cases, tmp_path / "s", web, cases=["msd"])
    with pytest.raises(ExportError, match=r"index\.html"):
        export_static(cases, tmp_path / "s", tmp_path / "nope")


def test_export_protects_sources_and_unrelated_files(tmp_path: Path) -> None:
    cases, web = _cases(tmp_path)
    for destination in (cases, web, tmp_path, cases / "nested", web / "nested"):
        with pytest.raises(ExportError, match=r"unsafe output|outside the input"):
            export_static(cases, destination, web)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    note = unrelated / "keep.txt"
    note.write_text("keep")
    with pytest.raises(ExportError, match="not a previous static export"):
        export_static(cases, unrelated, web)
    assert note.read_text() == "keep"
    with pytest.raises(ExportError, match="existing processed cases"):
        export_static(cases, tmp_path / "unknown", web, cases=["../raw"])
