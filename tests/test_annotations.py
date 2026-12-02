from __future__ import annotations

import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from anatomy_portal.annotations import dice
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap
from anatomy_portal.server import create_app


@pytest.fixture
def case(tmp_path: Path) -> Path:
    raw = write_phantom_case(tmp_path / "raw", axcodes="LPS")
    preprocess_case(raw, tmp_path / "cases" / "phantom", load_labelmap("abdomen"))
    return tmp_path / "cases" / "phantom"


@pytest.fixture
def client(case: Path) -> TestClient:
    return TestClient(create_app(case.parent))


def _liver_id(case: Path) -> int:
    labels = json.loads((case / "labels.json").read_text())["labels"]
    return next(lbl["id"] for lbl in labels if lbl["name"] == "liver")


def _geometry(affine_ras: np.ndarray, shape: tuple[int, ...]) -> dict[str, object]:
    """What the browser reports for a grid: LPS world, direction rows = voxel axis directions."""
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_ras
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    return {
        "dimensions": list(shape),
        "spacing": spacing.tolist(),
        "origin": lps[:3, 3].tolist(),
        "direction": (lps[:3, :3] / spacing).T.reshape(-1).tolist(),
    }


def _post(client: TestClient, mask: np.ndarray, geometry: dict[str, object], **meta: object):  # type: ignore[no-untyped-def]
    header = json.dumps({"geometry": geometry, **meta})
    body = gzip.compress(mask.astype(np.uint8).tobytes(order="F"))
    return client.post(
        "/api/cases/phantom/annotations", content=body, headers={"X-Annotation": header}
    )


def test_roundtrip_matches_reference(case: Path, client: TestClient) -> None:
    img = nib.load(case / "labels.nii.gz")
    lid = _liver_id(case)
    ref = np.asarray(img.dataobj) == lid
    r = _post(
        client,
        ref,
        _geometry(img.affine, img.shape),
        reference_label=lid,
        seed_slices={"axial": [3, 9]},
    )
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["reference"]["name"] == "liver" and rec["reference"]["dice"] == pytest.approx(1.0)
    assert rec["voxels"] == int(ref.sum())
    assert rec["volume_ml"] == pytest.approx(rec["reference"]["volume_ml"])
    assert rec["seed_slices"] == {"axial": [3, 9]} and "not ground truth" in rec["note"]
    saved = nib.load(case / "annotations" / f"{rec['id']}.nii.gz")
    assert np.allclose(saved.affine, img.affine) and np.array_equal(
        np.asarray(saved.dataobj) > 0, ref
    )
    assert client.get("/api/cases/phantom/annotations").json() == [rec]


def test_flipped_browser_grid_is_reoriented(case: Path, client: TestClient) -> None:
    """A browser grid with i/j running L/P (LPS order) lands on the same RAS voxels."""
    img = nib.load(case / "labels.nii.gz")
    lid = _liver_id(case)
    ref = np.asarray(img.dataobj) == lid
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    flip[:2, 3] = np.asarray(img.shape[:2]) - 1.0
    r = _post(
        client, ref[::-1, ::-1, :], _geometry(img.affine @ flip, img.shape), reference_label=lid
    )
    assert r.status_code == 201, r.text
    assert r.json()["reference"]["dice"] == pytest.approx(1.0)


def test_partial_mask_dice(case: Path, client: TestClient) -> None:
    img = nib.load(case / "labels.nii.gz")
    lid = _liver_id(case)
    ref = np.asarray(img.dataobj) == lid
    half = ref.copy()
    half[:, :, : img.shape[2] // 2] = False
    rec = _post(client, half, _geometry(img.affine, img.shape), reference_label=lid).json()
    assert rec["reference"]["dice"] == pytest.approx(dice(half, ref))
    assert 0 < rec["reference"]["dice"] < 1


@pytest.mark.parametrize(
    ("mutate", "detail"),
    [
        (lambda g, m: (dict(g, origin=[g["origin"][0] + 1.5, *g["origin"][1:]]), m), "align"),
        (lambda g, m: (g, m[:-1]), "exactly"),
        (lambda g, m: (dict(g, dimensions=[1, 2, 3]), m), "grid"),
    ],
)
def test_rejects_misaligned_or_wrong_size(
    case: Path, client: TestClient, mutate, detail: str
) -> None:  # type: ignore[no-untyped-def]
    img = nib.load(case / "labels.nii.gz")
    g, m = mutate(_geometry(img.affine, img.shape), np.zeros(img.shape, np.uint8))
    r = _post(client, m, g)
    assert r.status_code == 422 and detail in r.json()["detail"]
    assert not (case / "annotations").exists() or not list((case / "annotations").iterdir())


def test_rejects_bad_payloads(case: Path, client: TestClient) -> None:
    img = nib.load(case / "labels.nii.gz")
    header = json.dumps({"geometry": _geometry(img.affine, img.shape)})
    url = "/api/cases/phantom/annotations"
    assert (
        client.post(url, content=b"not gzip", headers={"X-Annotation": header}).status_code == 422
    )
    bomb = gzip.compress(bytes(int(np.prod(img.shape)) * 4))
    r = client.post(url, content=bomb, headers={"X-Annotation": header})
    assert r.status_code == 422 and "exactly" in r.json()["detail"]
    assert client.post(url, content=b"", headers={"X-Annotation": "{}"}).status_code == 422
    assert (
        client.post(
            "/api/cases/nope/annotations", content=b"", headers={"X-Annotation": header}
        ).status_code
        == 404
    )
    bad_ref = json.dumps({"geometry": _geometry(img.affine, img.shape), "reference_label": 200})
    body = gzip.compress(bytes(int(np.prod(img.shape))))
    assert client.post(url, content=body, headers={"X-Annotation": bad_ref}).status_code == 422
