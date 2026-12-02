from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from anatomy_portal.phantom import ORGANS, write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap


@pytest.mark.parametrize("codes", ["LPS", "LPI"])
def test_preprocess_reorients_and_keeps_volumes(tmp_path: Path, codes: str) -> None:
    case = write_phantom_case(tmp_path / "raw", axcodes=codes)
    res = preprocess_case(case, tmp_path / "out", load_labelmap())
    assert res.report.ok
    ct = nib.load(str(tmp_path / "out" / "ct.nii.gz"))
    lbl = nib.load(str(tmp_path / "out" / "labels.nii.gz"))
    assert "".join(nib.aff2axcodes(ct.affine)) == "RAS"
    assert np.allclose(ct.affine, lbl.affine)
    assert ct.get_data_dtype() == np.int16 and lbl.get_data_dtype() == np.uint8

    raw_masks = {
        o.name: int(
            np.count_nonzero(nib.load(str(case / "segmentations" / f"{o.name}.nii.gz")).dataobj)
        )
        for o in ORGANS
    }
    labels = {
        e["name"]: e for e in json.loads((tmp_path / "out" / "labels.json").read_text())["labels"]
    }
    overlap = res.overlap_voxels
    for name, n in raw_masks.items():
        assert abs(labels[name]["voxels"] - n) <= overlap
        assert labels[name]["status"] == "present"
    assert labels["pancreas"]["status"] == "absent"

    record = json.loads((tmp_path / "out" / "run_record.json").read_text())
    assert record["step"] == "preprocess"
    assert len(record["inputs"]) == 1 + len(ORGANS)
    assert all(len(e["sha256"]) == 64 for e in record["outputs"])


def test_preprocess_world_position_of_organ_centroid(tmp_path: Path) -> None:
    case = write_phantom_case(tmp_path / "raw", axcodes="LPI")
    preprocess_case(case, tmp_path / "out", load_labelmap())
    lbl = nib.load(str(tmp_path / "out" / "labels.nii.gz"))
    idx = np.argwhere(np.asarray(lbl.dataobj) == 1).mean(axis=0)
    centroid = lbl.affine @ np.array([*idx, 1.0])
    liver = next(o for o in ORGANS if o.name == "liver")
    assert centroid[:3] == pytest.approx(liver.center_mm, abs=2.0)


def test_preprocess_resample_isotropic(tmp_path: Path) -> None:
    case = write_phantom_case(tmp_path / "raw")
    res = preprocess_case(case, tmp_path / "out", load_labelmap(), spacing_mm=2.0)
    assert res.report.ok
    lbl = nib.load(str(tmp_path / "out" / "labels.nii.gz"))
    assert np.linalg.norm(lbl.affine[:3, :3], axis=0) == pytest.approx([2.0, 2.0, 2.0])
    labels = {
        e["name"]: e for e in json.loads((tmp_path / "out" / "labels.json").read_text())["labels"]
    }
    liver = next(o for o in ORGANS if o.name == "liver")
    assert labels["liver"]["volume_ml"] == pytest.approx(liver.volume_ml, rel=0.06)


def test_preprocess_stops_on_invalid_input(tmp_path: Path) -> None:
    case = write_phantom_case(tmp_path / "raw")
    img = nib.load(str(case / "segmentations" / "liver.nii.gz"))
    nib.save(
        nib.Nifti1Image(np.asarray(img.dataobj)[:-1], img.affine),
        str(case / "segmentations" / "liver.nii.gz"),
    )
    res = preprocess_case(case, tmp_path / "out", load_labelmap())
    assert not res.report.ok
    assert not (tmp_path / "out" / "labels.nii.gz").exists()
    assert (tmp_path / "out" / "validation.json").exists()


def test_preprocess_mr_keeps_signal_and_records_window(tmp_path: Path) -> None:
    case = write_phantom_case(tmp_path / "raw", modality="MRI")
    res = preprocess_case(case, tmp_path / "out", load_labelmap(), spacing_mm=2.0, modality="MRI")
    assert res.report.ok
    assert "hu_range" not in {c.name for c in res.report.checks}
    img = np.asarray(nib.load(str(tmp_path / "out" / "ct.nii.gz")).dataobj)
    assert img.min() >= 0 and img.max() > 500
    rec = json.loads((tmp_path / "out" / "run_record.json").read_text())
    assert rec["modality"] == "MRI"
    lo, hi = rec["display_window"]
    assert 0 <= lo < hi <= img.max()
    assert "MR signal" in rec["parameters"]["image_dtype"]


def test_preprocess_rejects_unknown_modality(tmp_path: Path) -> None:
    case = write_phantom_case(tmp_path / "raw")
    with pytest.raises(ValueError, match="modality"):
        preprocess_case(case, tmp_path / "out", load_labelmap(), modality="PET")
