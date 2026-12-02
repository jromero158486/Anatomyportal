from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from anatomy_portal.phantom import ORGANS, write_phantom_case
from anatomy_portal.preprocess import mask_paths
from anatomy_portal.registry import load_labelmap
from anatomy_portal.validate import Status, validate_case


def _status(report, name):  # type: ignore[no-untyped-def]
    return next(c.status for c in report.checks if c.name == name)


@pytest.mark.parametrize("codes", ["RAS", "LPS", "LPI"])
def test_phantom_passes_and_volumes_match_analytic(tmp_path: Path, codes: str) -> None:
    case = write_phantom_case(tmp_path / codes, axcodes=codes)
    report = validate_case(case / "ct.nii.gz", mask_paths(case, load_labelmap()))
    assert report.ok, report.to_dict()
    assert _status(report, "itk_cross_check") == Status.PASS
    assert report.geometry is not None
    assert "".join(report.geometry.axcodes) == codes
    vols = {m.name: m.volume_ml for m in report.masks}
    for organ in ORGANS:
        assert vols[organ.name] == pytest.approx(organ.volume_ml, rel=0.06), organ.name


def test_mask_with_wrong_affine_fails(phantom_case: Path) -> None:
    liver = phantom_case / "segmentations" / "liver.nii.gz"
    img = nib.load(str(liver))
    shifted = img.affine.copy()
    shifted[0, 3] += 5.0
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj), shifted), str(liver))
    report = validate_case(phantom_case / "ct.nii.gz", {"liver": liver})
    assert not report.ok
    assert _status(report, "mask:liver") == Status.FAIL


def test_mask_with_wrong_shape_fails(phantom_case: Path, tmp_path: Path) -> None:
    ct = nib.load(str(phantom_case / "ct.nii.gz"))
    bad = tmp_path / "bad.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), ct.affine), str(bad))
    report = validate_case(phantom_case / "ct.nii.gz", {"bad": bad})
    assert _status(report, "mask:bad") == Status.FAIL


def test_empty_mask_warns(phantom_case: Path, tmp_path: Path) -> None:
    ct = nib.load(str(phantom_case / "ct.nii.gz"))
    empty = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(ct.shape, np.uint8), ct.affine), str(empty))
    report = validate_case(phantom_case / "ct.nii.gz", {"empty": empty})
    assert report.ok
    assert _status(report, "mask:empty") == Status.WARN


@pytest.mark.parametrize(
    ("scode", "qcode", "forms", "itk"),
    [
        (2, 1, Status.WARN, Status.FAIL),
        (1, 1, Status.WARN, Status.PASS),
        (0, 1, Status.PASS, Status.PASS),
    ],
)
def test_sform_qform_disagreement_is_caught(
    phantom_case: Path, tmp_path: Path, scode: int, qcode: int, forms: Status, itk: Status
) -> None:
    ct = nib.load(str(phantom_case / "ct.nii.gz"))
    img = nib.Nifti1Image(np.asarray(ct.dataobj), ct.affine)
    shifted = ct.affine.copy()
    shifted[:3, 3] += 20.0
    img.set_qform(shifted, code=qcode)
    img.set_sform(ct.affine, code=scode)
    path = tmp_path / "forms.nii.gz"
    nib.save(img, str(path))
    report = validate_case(path)
    assert _status(report, "sform_qform") == forms
    assert _status(report, "itk_cross_check") == itk


def test_non_ct_intensities_warn(tmp_path: Path) -> None:
    path = tmp_path / "flat.nii.gz"
    nib.save(nib.Nifti1Image(np.full((8, 8, 8), 100, np.int16), np.eye(4)), str(path))
    report = validate_case(path)
    assert report.ok
    assert _status(report, "hu_range") == Status.WARN


def test_unreadable_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "x.nii.gz"
    path.write_bytes(b"not a nifti")
    assert not validate_case(path).ok


def test_nan_voxels_fail(tmp_path: Path) -> None:
    data = np.zeros((4, 4, 4), np.float32)
    data[0, 0, 0] = np.nan
    path = tmp_path / "nan.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    assert not validate_case(path).ok
