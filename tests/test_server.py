from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anatomy_portal.mesh import build_meshes
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap
from anatomy_portal.server import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    raw = write_phantom_case(tmp_path / "raw")
    cases = tmp_path / "cases"
    src = {"dataset": "totalsegmentator_small_v201", "case": "phantom"}
    preprocess_case(raw, cases / "phantom", load_labelmap("abdomen"), source=src)
    build_meshes(cases / "phantom")
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>ap</title>")
    return TestClient(create_app(cases, web))


def test_cases_and_detail(client: TestClient) -> None:
    assert client.get("/api/cases").json() == [
        {"id": "phantom", "modality": "CT", "subject": None, "structures": 5, "meshes": True}
    ]
    d = client.get("/api/cases/phantom").json()
    assert d["modality"] == "CT" and d["display_window"] is None
    assert "not for diagnosis" in d["disclaimer"]
    assert d["attribution"]["licence"] == "CC-BY-4.0"
    assert len(d["meshes"]["meshes"]) == 5
    assert d["files"]["ct.nii.gz"] == "/api/cases/phantom/files/ct.nii.gz"


def test_files_and_static(client: TestClient) -> None:
    r = client.get("/api/cases/phantom/files/meshes.bin.gz")
    assert r.status_code == 200 and r.content[:2] == b"\x1f\x8b"
    assert client.get("/api/cases/phantom/files/ct.nii.gz").content[:2] == b"\x1f\x8b"
    assert "<title>ap</title>" in client.get("/").text


@pytest.mark.parametrize(
    "path",
    [
        "/api/cases/nope",
        "/api/cases/phantom/files/run_record.json",
        "/api/cases/phantom/files/..%2Fphantom%2Flabels.json",
        "/api/cases/..%2F..%2Fetc/files/ct.nii.gz",
    ],
)
def test_rejects_unknown_or_unsafe(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404


def test_case_without_source(tmp_path: Path) -> None:
    raw = write_phantom_case(tmp_path / "raw")
    preprocess_case(raw, tmp_path / "c" / "p1", load_labelmap("abdomen"))
    d = TestClient(create_app(tmp_path / "c")).get("/api/cases/p1").json()
    assert d["attribution"] is None and d["meshes"] is None
    assert json.loads((tmp_path / "c" / "p1" / "labels.json").read_text())["labels"]


def test_predictions_listed_and_served(tmp_path: Path) -> None:
    from anatomy_portal.segment import run_segmentation

    raw = write_phantom_case(tmp_path / "raw")
    cases = tmp_path / "cases"
    preprocess_case(raw, cases / "phantom", load_labelmap("abdomen"))
    c = TestClient(create_app(cases))
    assert c.get("/api/cases/phantom").json()["predictions"] == []
    run_segmentation(cases / "phantom", "synthetic")
    (p,) = c.get("/api/cases/phantom").json()["predictions"]
    assert p["id"] == "synthetic" and p["model"]["synthetic"] is True
    assert p["file"] == "/api/cases/phantom/predictions/synthetic/labels.nii.gz"
    assert "not ground truth" in p["agreement"]["note"]
    assert c.get(p["file"]).content[:2] == b"\x1f\x8b"
    assert c.get("/api/cases/phantom/predictions/nope/labels.nii.gz").status_code == 404
    assert c.get("/api/cases/phantom/predictions/..%2F/labels.nii.gz").status_code == 404


def test_case_evaluations_served(tmp_path: Path) -> None:
    from anatomy_portal.evaluate import run_evaluation

    raw = write_phantom_case(tmp_path / "raw")
    cases = tmp_path / "cases"
    preprocess_case(raw, cases / "phantom", load_labelmap("abdomen"))
    run_evaluation([cases / "phantom"], ["liver"], [3], ["sdf"], tmp_path / "evaluations" / "r1")
    client = TestClient(create_app(cases))
    ev = client.get("/api/cases/phantom").json()["evaluations"]
    assert [e["name"] for e in ev] == ["r1"]
    assert ev[0]["metric_kind"] == "agreement" and ev[0]["reference_kind"] == "unverified"
    assert ev[0]["rows"][0]["method"] == "sdf" and ev[0]["rows"][0]["k"] == 3


def test_mr_case_reports_modality_and_window(tmp_path: Path) -> None:
    raw = write_phantom_case(tmp_path / "raw", modality="MRI")
    cases = tmp_path / "cases"
    preprocess_case(raw, cases / "phantom_mr", load_labelmap("abdomen"), modality="MRI")
    client = TestClient(create_app(cases))
    assert client.get("/api/cases").json()[0]["modality"] == "MRI"
    d = client.get("/api/cases/phantom_mr").json()
    assert d["modality"] == "MRI"
    assert d["display_window"][0] < d["display_window"][1]
