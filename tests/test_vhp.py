from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import nibabel as nib
import numpy as np
import pytest

from anatomy_portal.registry import load_registry
from anatomy_portal.vhp import (
    BASE_URL,
    CASES,
    COURTESY,
    HEADER_BYTES,
    SliceHeader,
    assemble,
    fetch_vhp,
    parse_header,
    parse_index,
    read_slice,
    resample_z,
    select,
)

HDR = """\tSeries Number....: {series}
Slice Thickness (mm).....................: {thick}
Image matrix size - X....................: {n}
Image matrix size - Y....................: {n}
Image pixel size - X.....................: {px}
Image location...........................: {loc}
Center R coord of plane image............: -2
Center A coord of plane image............: 61
"""


def _fre(img: np.ndarray) -> bytes:
    return b"IMGF" + bytes(HEADER_BYTES - 4) + (img.astype(np.int32) + 1024).astype(">u2").tobytes()


def _h(name: str, loc: float, px: float = 0.898438, series: str = "2", n: int = 4) -> SliceHeader:
    return parse_header(name, HDR.format(series=series, thick=3, n=n, px=px, loc=loc))


def test_parse_header_and_index() -> None:
    h = _h("c_vm1", -51.0)
    assert (h.series, h.location_mm, h.pixel_mm, h.center_a, h.rows) == (
        "2",
        -51.0,
        0.898438,
        61,
        4,
    )
    idx = parse_index(
        "./Male/radiological/normalCT:\ntotal 2\n"
        "-r--r--r--   1 root     VhpMale    56013 Mar 10  1995 c_vm1557.fre.Z\n"
        "./Male/radiological/normalCTHeaders:\n"
        "-r--r--r--   1 root     VhpMale    16013 Mar 10  1995 c_vm1557.fre.txt\n"
    )
    assert idx == {
        "radiological/normalCT": {"c_vm1557.fre.Z": 56013},
        "radiological/normalCTHeaders": {"c_vm1557.fre.txt": 16013},
    }


def test_read_slice_hu_and_compressed() -> None:
    img = np.arange(16, dtype=np.int16).reshape(4, 4) * 100 - 1024
    assert np.array_equal(read_slice(_fre(img), 4, 4), img)
    with pytest.raises(ValueError, match="GE Genesis"):
        read_slice(b"nope", 4, 4)


def test_select_filters_series_block_and_sorts() -> None:
    hs = [_h("a", 3.0), _h("b", 0.0), _h("c", 1.0, px=0.9375), _h("d", 2.0, series="5")]
    assert [h.name for h in select(hs, CASES["vhp_m_ct3"])] == ["b", "a"]


def test_resample_keeps_majority_subgrid_and_bridges_one_gap() -> None:
    z = [0.0, 3.0, 4.0, 7.0, 13.0, 16.0]  # 1 mm offset after z=3, missing slice at 10
    imgs = [np.full((2, 2), v, np.int16) for v in z]
    out, grid, gap = resample_z(z, imgs, 3.0)
    assert grid == [1.0, 4.0, 7.0, 10.0, 13.0, 16.0] and gap == 6.0
    assert out[0, 0].tolist() == [1, 4, 7, 10, 13, 16]
    with pytest.raises(ValueError, match="too wide"):
        resample_z([0.0, 3.0, 13.0], imgs[:3], 3.0)


def test_assemble_is_ras_with_ge_axes() -> None:
    img = np.zeros((4, 4), np.int16)
    img[0, 0] = 100  # row 0 = anterior, column 0 = patient right
    vol, info = assemble([_h("a", 0.0), _h("b", 3.0)], [img, img], 3.0)
    can = nib.as_closest_canonical(vol)
    assert nib.aff2axcodes(can.affine) == ("R", "A", "S") and info["output_slices"] == 2
    ijk = np.argwhere(np.asarray(can.dataobj)[..., 0] == 100)[0]
    r, a, _ = nib.affines.apply_affine(can.affine, [*ijk, 0])
    assert r > -2 and a > 61  # right of and anterior to the image centre


def test_fetch_vhp_with_cap_retry_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anatomy_portal.vhp.time.sleep", lambda s: None)
    slices = {f"c_vm{i}": float(3 * i) for i in range(4)}
    files: dict[str, bytes] = {}
    for name, loc in slices.items():
        files[f"radiological/normalCTHeaders/{name}.fre.txt"] = HDR.format(
            series=2, thick=3, n=4, px=0.898438, loc=loc
        ).encode()
        files[f"radiological/normalCT/{name}.fre.Z"] = gzip.compress(
            _fre(np.full((4, 4), int(loc)))
        )
    files["INDEX"] = "".join(
        f"./Male/{d}:\n"
        + "".join(
            f"-r--r--r--   1 root     VhpMale {len(v):8d} Mar 10  1995 {k.rsplit('/', 1)[1]}\n"
            for k, v in files.items()
            if k.startswith(d + "/")
        )
        for d in ("radiological/normalCT", "radiological/normalCTHeaders")
    ).encode()
    calls: dict[str, int] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        rel = str(req.url).removeprefix(BASE_URL + "/")
        calls[rel] = calls.get(rel, 0) + 1
        if rel.endswith("c_vm1.fre.Z") and calls[rel] == 1:
            return httpx.Response(403, content=b"<!DOCTYPE html>")
        if rel.endswith("c_vm2.fre.Z"):
            return httpx.Response(403, content=b"<!DOCTYPE html>")
        return httpx.Response(200, content=files[rel])

    monkeypatch.setattr("anatomy_portal.vhp.uncompress", lambda b: gzip.decompress(b))
    ds = load_registry().get("visible_human_male")
    out = fetch_vhp(
        ds, "vhp_m_ct3", tmp_path, max_bytes=10**6, transport=httpx.MockTransport(handler)
    )
    vol = nib.load(out)
    assert vol.shape == (4, 4, 4) and np.asarray(vol.dataobj)[0, 0].tolist() == [0, 3, 6, 9]
    rec = json.loads((tmp_path / "fetch_visible_human_male_vhp_m_ct3.json").read_text())
    assert rec["credit"] == COURTESY and rec["unavailable_slices"] == ["c_vm2"]
    assert rec["z_resampling"]["max_gap_mm"] == 6.0
    with pytest.raises(RuntimeError, match="cap"):
        fetch_vhp(
            ds, "vhp_m_ct3", tmp_path / "b", max_bytes=100, transport=httpx.MockTransport(handler)
        )


def test_registry_entry_has_nlm_credit() -> None:
    ds = load_registry().get("visible_human_male")
    assert ds.credit == COURTESY and ds.reference == "model" and ds.default_cases == ["vhp_m_ct3"]
