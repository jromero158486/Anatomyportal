from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from anatomy_portal.geometry import (
    axcodes_from_affine,
    obliquity_degrees,
    shear_degrees,
    spacing_from_affine,
)
from anatomy_portal.phantom import ras_affine


@pytest.mark.parametrize("codes", ["RAS", "LPS", "LPI", "ASR", "PIL"])
def test_axcodes_and_spacing_roundtrip(codes: str) -> None:
    aff = ras_affine((0.8, 1.2, 2.5), (10, 11, 12), codes)
    assert "".join(axcodes_from_affine(aff)) == codes
    assert spacing_from_affine(aff) == pytest.approx((0.8, 1.2, 2.5))
    assert shear_degrees(aff) == pytest.approx(0.0, abs=1e-9)
    assert obliquity_degrees(aff) == pytest.approx(0.0, abs=1e-6)


def test_ras_affine_centres_grid() -> None:
    aff = ras_affine((2.0, 2.0, 2.0), (11, 11, 11), "LPS")
    centre = aff @ np.array([5, 5, 5, 1.0])
    assert centre[:3] == pytest.approx([0, 0, 0])


def test_oblique_and_shear_detection() -> None:
    theta = np.radians(10)
    rot = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    aff = np.eye(4)
    aff[:3, :3] = rot
    assert obliquity_degrees(aff) == pytest.approx(10.0, abs=1e-6)
    assert shear_degrees(aff) == pytest.approx(0.0, abs=1e-6)
    aff[0, 1] = 0.2
    assert shear_degrees(aff) > 1.0


def test_invalid_axcodes() -> None:
    with pytest.raises(ValueError):
        ras_affine((1, 1, 1), (2, 2, 2), "RRS")


def test_canonical_preserves_world_position() -> None:
    aff = ras_affine((1.0, 2.0, 3.0), (8, 9, 10), "LPI")
    data = np.zeros((8, 9, 10), dtype=np.int16)
    data[1, 2, 3] = 7
    canon = nib.as_closest_canonical(nib.Nifti1Image(data, aff))
    idx = np.argwhere(np.asarray(canon.dataobj) == 7)[0]
    world_before = aff @ np.array([1, 2, 3, 1.0])
    world_after = canon.affine @ np.array([*idx, 1.0])
    assert world_after == pytest.approx(world_before)
    assert "".join(nib.aff2axcodes(canon.affine)) == "RAS"
