from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from anatomy_portal.evaluate import (
    EvaluationError,
    annotated_slices,
    bootstrap_ci,
    metric_note,
    nearest_slice,
    random_walker_3d,
    run_evaluation,
    sdf_interpolation,
)
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap
from anatomy_portal.segment import run_segmentation


@pytest.fixture
def case(phantom_case: Path, tmp_path: Path) -> Path:
    out = tmp_path / "processed"
    preprocess_case(phantom_case, out, load_labelmap("abdomen"))
    return out


def _cone(shape: tuple[int, int, int] = (40, 40, 21)) -> np.ndarray:
    """Disc radius grows linearly with z: shape-based interpolation recovers it exactly."""
    x, y = np.mgrid[: shape[0], : shape[1]] - (shape[0] - 1) / 2
    r = np.hypot(x, y)
    out = np.zeros(shape, dtype=bool)
    for z in range(shape[2]):
        out[:, :, z] = r <= 4 + z * 0.6
    return out


def test_annotated_slices_cover_extent() -> None:
    m = np.zeros((4, 4, 30), dtype=bool)
    m[1:3, 1:3, 5:26] = True
    zs = annotated_slices(m, 5)
    assert zs[0] == 5 and zs[-1] == 25 and len(zs) == 5
    assert annotated_slices(np.zeros((2, 2, 2), dtype=bool), 3).size == 0
    with pytest.raises(ValueError):
        annotated_slices(m, 1)


@pytest.mark.parametrize("method", [nearest_slice, sdf_interpolation, random_walker_3d])
def test_key_slices_are_kept(method: object) -> None:
    cone = _cone()
    zs = annotated_slices(cone, 4)
    sparse = np.zeros_like(cone)
    sparse[:, :, zs] = cone[:, :, zs]
    ct = np.where(cone, 100, 0).astype(np.int16)
    out = method(sparse, zs, ct, (1.0, 1.0, 1.0))  # type: ignore[operator]
    assert out.shape == cone.shape
    for z in zs:
        assert np.array_equal(out[:, :, z], cone[:, :, z])


def test_sdf_interpolation_beats_nearest_on_cone() -> None:
    cone = _cone()
    zs = annotated_slices(cone, 3)
    sparse = np.zeros_like(cone)
    sparse[:, :, zs] = cone[:, :, zs]

    def dice(a: np.ndarray) -> float:
        return 2 * float((a & cone).sum()) / float(a.sum() + cone.sum())

    ct = np.zeros(cone.shape, dtype=np.int16)
    d_sdf = dice(sdf_interpolation(sparse, zs, ct, (1.0, 1.0, 1.0)))
    d_nn = dice(nearest_slice(sparse, zs, ct, (1.0, 1.0, 1.0)))
    assert d_sdf > 0.97
    assert d_sdf > d_nn


def test_random_walker_follows_intensity_edge() -> None:
    cone = _cone()
    zs = annotated_slices(cone, 3)
    sparse = np.zeros_like(cone)
    sparse[:, :, zs] = cone[:, :, zs]
    ct = np.where(cone, 250, -150).astype(np.int16)
    out = random_walker_3d(sparse, zs, ct, (1.0, 1.0, 1.0))
    assert 2 * float((out & cone).sum()) / float(out.sum() + cone.sum()) > 0.98


def test_random_walker_percentile_window_for_mr_signal() -> None:
    cone = _cone()
    zs = annotated_slices(cone, 3)
    sparse = np.zeros_like(cone)
    sparse[:, :, zs] = cone[:, :, zs]
    mr = np.where(cone, 900, 300).astype(np.int16)
    auto = random_walker_3d(sparse, zs, mr, (1.0, 1.0, 1.0), window=None)
    assert 2 * float((auto & cone).sum()) / float(auto.sum() + cone.sum()) > 0.98


def test_bootstrap_ci_brackets_mean() -> None:
    v = [0.8, 0.85, 0.9, 0.95]
    ci = bootstrap_ci(v, seed=1)
    assert ci is not None and ci[0] <= np.mean(v) <= ci[1]
    assert bootstrap_ci(v, seed=1) == ci
    assert bootstrap_ci([0.9]) is None


def test_metric_note_requires_manual_reference() -> None:
    assert metric_note({"a": "manual", "b": "analytic"})[0] == "accuracy"
    assert metric_note({"a": "manual", "b": "model"})[0] == "agreement"
    assert metric_note({"a": "unverified"})[0] == "agreement"


def test_run_evaluation_writes_report(case: Path, tmp_path: Path) -> None:
    run_segmentation(case, "synthetic")
    out = tmp_path / "evaluations" / "phantom"
    res = run_evaluation(
        [case], ["liver", "spleen"], [3, 5], ["sdf", "nearest", "model:synthetic"], out
    )
    assert res["metric_kind"] == "agreement"  # phantom without a registry source
    assert res["reference_kinds"] == {"processed": "unverified"}
    methods = {(s["method"], s["k"]) for s in res["summary"]}
    assert ("model:synthetic", None) in methods and ("sdf", 5) in methods
    sdf5 = [r for r in res["rows"] if r["method"] == "sdf" and r["k"] == 5]
    assert all(r["dice"] > 0.9 for r in sdf5)
    stored = json.loads((out / "evaluation.json").read_text())
    assert stored["git"] and stored["inputs"]
    report = (out / "report.txt").read_text()
    assert "agreement" in report and "not for diagnosis" in report


def test_run_evaluation_rejects_unknowns(case: Path, tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="unknown method"):
        run_evaluation([case], ["liver"], [3], ["magic"], tmp_path / "e")
    with pytest.raises(EvaluationError, match="unknown organ"):
        run_evaluation([case], ["brain"], [3], ["sdf"], tmp_path / "e")
    with pytest.raises(EvaluationError, match="no stored prediction"):
        run_evaluation([case], ["liver"], [3], ["model:monai-wholebody"], tmp_path / "e")
