import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from anatomy_portal.cryo import CRYO_COLS, CRYO_ROWS, read_cryo, register, synthetic_cryo


def _ellipse(shape: tuple[int, int], c: tuple[float, float], r: tuple[float, float]) -> np.ndarray:
    y, x = np.mgrid[: shape[0], : shape[1]]
    return ((y - c[0]) / r[0]) ** 2 + ((x - c[1]) / r[1]) ** 2 <= 1


def test_read_cryo_is_planar_rgb() -> None:
    planes = np.zeros((3, CRYO_ROWS, CRYO_COLS), np.uint8)
    planes[0, 0, 0], planes[1, 0, 1], planes[2, 1, 0] = 10, 20, 30
    rgb = read_cryo(planes.tobytes())
    assert rgb.shape == (CRYO_ROWS, CRYO_COLS, 3)
    assert (rgb[0, 0, 0], rgb[0, 1, 1], rgb[1, 0, 2]) == (10, 20, 30)
    with pytest.raises(ValueError, match="planar RGB"):
        read_cryo(b"\0" * 100)


def test_register_recovers_permutation_scale_and_shift() -> None:
    ct = _ellipse((120, 120), (60, 55), (30, 45)) & ~_ellipse((120, 120), (40, 80), (12, 12))
    # photo = A @ ct + t with a swapped, flipped axis and 3x scale
    a = 3.0 * np.array([[0.0, 1.0], [-1.0, 0.0]])
    t = np.array([20.0, 400.0])
    inv = np.linalg.inv(a)
    photo = ndimage.affine_transform(ct.astype(float), inv, -inv @ t, output_shape=(420, 440)) > 0.5
    fit = register(photo, ct)
    assert fit.iou > 0.95
    np.testing.assert_allclose(fit.matrix, a, atol=0.15)


def test_synthetic_cryo_and_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from anatomy_portal.phantom import write_phantom_case
    from anatomy_portal.preprocess import preprocess_case
    from anatomy_portal.registry import load_labelmap
    from anatomy_portal.server import create_app

    phantom_case = tmp_path / "c" / "p1"
    preprocess_case(write_phantom_case(tmp_path / "raw"), phantom_case, load_labelmap("abdomen"))
    out = synthetic_cryo(phantom_case)
    meta = json.loads(out.read_text())
    assert meta["slices"] and meta["method"] == "synthetic"
    s = meta["slices"][0]
    assert len(s["corners_lps"]) == 3 and s["corners_lps"][0][2] == pytest.approx(s["z_mm"])
    client = TestClient(create_app(phantom_case.parent))
    d = client.get(f"/api/cases/{phantom_case.name}").json()
    assert d["cryo"]["slices"][0]["file"].endswith(f"/cryo/{s['name']}.webp")
    r = client.get(d["cryo"]["slices"][0]["file"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert client.get(f"/api/cases/{phantom_case.name}/cryo/..%2Fct.nii.gz").status_code == 404
