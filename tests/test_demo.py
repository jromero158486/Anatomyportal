from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from anatomy_portal import demo
from anatomy_portal.phantom import write_phantom_case


def test_demo_reuses_verified_data_and_repairs_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: list[str] = []

    def fetch(ds: Any, ids: list[str], lm: Any, out: Path, **kwargs: Any) -> list[Path]:
        assert kwargs["max_bytes"] == 150_000_000
        downloads.extend(ids)
        raw = write_phantom_case(out / demo.CASE)
        return sorted(raw.rglob("*.nii.gz"))

    monkeypatch.setattr(demo, "fetch_cases", fetch)
    first = demo.prepare_demo(tmp_path)
    assert downloads == [demo.CASE]
    assert demo.outputs_valid(first, tmp_path / "processed")
    marker = tmp_path / "demo.json"
    modified = marker.stat().st_mtime_ns
    assert demo.prepare_demo(tmp_path) == first
    assert marker.stat().st_mtime_ns == modified
    assert downloads == [demo.CASE]
    package = tmp_path / "packages" / f"anatomy-demo-v1-{demo.CASE}.zip"
    with zipfile.ZipFile(package) as archive:
        assert f"{demo.CASE}/ct.nii.gz" in archive.namelist()
        assert "CC-BY-4.0" in archive.read("NOTICE.txt").decode()
        assert json.loads(archive.read("demo.json"))["recipe"] == first["recipe"]
    (tmp_path / "processed" / demo.CASE / "ct.nii.gz").write_bytes(b"corrupt")
    repaired = demo.prepare_demo(tmp_path)
    assert demo.outputs_valid(repaired, tmp_path / "processed")
    assert downloads == [demo.CASE]


def test_cache_refuses_paths_outside_its_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"test")
    assert not demo.outputs_valid({"outputs": [{"path": "../outside"}]}, tmp_path / "data")
