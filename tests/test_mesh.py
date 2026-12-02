from __future__ import annotations

import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from anatomy_portal.mesh import build_meshes
from anatomy_portal.phantom import ORGANS, write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap


@pytest.fixture(params=["RAS", "LPS"])
def case(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    raw = write_phantom_case(tmp_path / "raw", axcodes=request.param)
    out = tmp_path / "case"
    preprocess_case(raw, out, load_labelmap("abdomen"))
    return out


def _mesh_arrays(case: Path, entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blob = gzip.decompress((case / "meshes.bin.gz").read_bytes())
    n, t, off = entry["points"], entry["triangles"], entry["offset"]
    pos = np.frombuffer(blob, np.float32, n * 3, off).reshape(n, 3)
    nrm = np.frombuffer(blob, np.float32, n * 3, off + n * 12).reshape(n, 3)
    tri = np.frombuffer(blob, np.uint32, t * 3, off + n * 24).reshape(t, 3)
    return pos, nrm, tri


def test_meshes_match_phantom_organs(case: Path) -> None:
    manifest = build_meshes(case)
    meshes = {m["name"]: m for m in manifest["meshes"]}  # type: ignore[union-attr]
    assert set(meshes) == {o.name for o in ORGANS}
    for organ in ORGANS:
        m = meshes[organ.name]
        assert m["voxel_volume_ml"] == pytest.approx(organ.volume_ml, rel=0.03)
        # Smoothed surfaces sit slightly inside voxel faces; coarse 3-4 mm phantom voxels.
        assert m["mesh_volume_ml"] == pytest.approx(organ.volume_ml, rel=0.2)
        pos, nrm, tri = _mesh_arrays(case, m)
        assert tri.max() < len(pos)
        assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-3)
        assert np.allclose(pos.mean(axis=0), m["centroid_lps"], atol=4.0)


def test_mesh_centroid_is_lps_of_voxel_centroid(case: Path) -> None:
    manifest = build_meshes(case)
    img = nib.load(case / "labels.nii.gz")
    data = np.asarray(img.dataobj)
    liver = next(m for m in manifest["meshes"] if m["name"] == "liver")  # type: ignore[union-attr]
    ras = nib.affines.apply_affine(img.affine, np.argwhere(data == liver["id"]).mean(axis=0))
    assert np.allclose(liver["centroid_lps"], [-ras[0], -ras[1], ras[2]], atol=1e-2)
    organ = next(o for o in ORGANS if o.name == "liver")
    assert np.allclose(ras, organ.center_mm, atol=2.0)


def test_mesh_files_and_record(case: Path) -> None:
    build_meshes(case, smoothing_iterations=0, max_triangles=500)
    manifest = json.loads((case / "meshes.json").read_text())
    assert manifest["space"] == "LPS"
    assert all(m["triangles"] <= 600 for m in manifest["meshes"])
    record = json.loads((case / "mesh_record.json").read_text())
    assert record["parameters"]["max_triangles"] == 500
    assert {o["path"] for o in record["outputs"]} == {"meshes.bin.gz", "meshes.json"}
