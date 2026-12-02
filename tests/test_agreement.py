from __future__ import annotations

import numpy as np
import pytest

from anatomy_portal.agreement import label_agreement, summarise, surface_distances
from anatomy_portal.registry import Label

LABELS = [Label(id=1, name="a", color="#ff0000"), Label(id=2, name="b", color="#00ff00")]


def cube(shape: tuple[int, int, int], lo: int, hi: int, shift: int = 0) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[lo + shift : hi + shift, lo:hi, lo:hi] = True
    return m


def test_identical_masks() -> None:
    m = cube((30, 30, 30), 5, 20)
    assert surface_distances(m, m, (1.0, 1.0, 1.0)) == (0.0, 0.0)
    ref = m.astype(np.uint8)
    (row,) = label_agreement(ref, ref, (2.0, 2.0, 2.0), LABELS)
    assert row["dice"] == 1.0 and row["fp_voxels"] == row["fn_voxels"] == 0
    assert row["reference_ml"] == row["prediction_ml"] == pytest.approx(15**3 * 8 / 1000)
    assert row["status"] == "both"


@pytest.mark.parametrize(("shift", "spacing"), [(2, 1.0), (3, 1.5), (1, 4.0)])
def test_shift_gives_hd95_along_axis(shift: int, spacing: float) -> None:
    ref = cube((40, 40, 40), 8, 28)
    pred = cube((40, 40, 40), 8, 28, shift=shift)
    hd95, assd = surface_distances(ref, pred, (spacing, 1.0, 1.0))  # type: ignore[misc]
    assert hd95 == pytest.approx(shift * spacing)
    assert 0 < assd < shift * spacing


def test_anisotropic_spacing_uses_world_mm() -> None:
    ref = cube((40, 40, 40), 8, 28)
    pred = np.zeros_like(ref)
    pred[8:28, 8:28, 8:30] = True  # grows 2 voxels along axis 2
    hd_iso = surface_distances(ref, pred, (1.0, 1.0, 1.0))
    hd_z = surface_distances(ref, pred, (1.0, 1.0, 3.0))
    assert hd_iso is not None and hd_z is not None
    assert hd_z[0] == pytest.approx(3 * hd_iso[0])


def test_missed_and_extra_structures() -> None:
    ref = np.zeros((20, 20, 20), dtype=np.uint8)
    pred = np.zeros_like(ref)
    ref[2:8, 2:8, 2:8] = 1
    pred[12:18, 12:18, 12:18] = 2
    rows = {r["name"]: r for r in label_agreement(ref, pred, (1.0, 1.0, 1.0), LABELS)}
    assert rows["a"]["status"] == "missed" and rows["a"]["dice"] == 0.0
    assert rows["a"]["hd95_mm"] is None and rows["a"]["fn_voxels"] == 216
    assert rows["b"]["status"] == "extra" and rows["b"]["fp_voxels"] == 216
    s = summarise(list(rows.values()))
    assert s["missed"] == ["a"] and s["extra"] == ["b"] and s["median_hd95_mm"] is None


def test_absent_everywhere_is_skipped_and_grid_checked() -> None:
    ref = np.zeros((10, 10, 10), dtype=np.uint8)
    assert label_agreement(ref, ref, (1.0, 1.0, 1.0), LABELS) == []
    with pytest.raises(ValueError, match="grid mismatch"):
        label_agreement(ref, np.zeros((10, 10, 9), dtype=np.uint8), (1.0, 1.0, 1.0), LABELS)


def test_border_touching_mask_has_surface() -> None:
    ref = np.zeros((10, 10, 10), dtype=bool)
    ref[:, :, :5] = True
    pred = np.zeros_like(ref)
    pred[:, :, :6] = True
    d = surface_distances(ref, pred, (1.0, 1.0, 1.0))
    assert d is not None and d[0] == pytest.approx(1.0)


def test_summarise_skips_structures_the_reference_does_not_annotate() -> None:
    rows = [
        {"name": "liver", "status": "both", "dice": 0.9, "hd95_mm": 2.0},
        {"name": "colon", "status": "extra", "dice": 0.0, "hd95_mm": None},
    ]
    s = summarise(rows, ["colon"])
    assert s["mean_dice"] == 0.9 and s["structures"] == 1 and s["extra"] == []
    assert s["not_annotated"] == ["colon"]
