from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from typer.testing import CliRunner

from anatomy_portal.cli import app
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.preprocess import preprocess_case
from anatomy_portal.registry import load_labelmap
from anatomy_portal.segment import (
    SegmentationError,
    list_predictions,
    prediction_dir,
    run_segmentation,
)


@pytest.fixture
def case(tmp_path: Path) -> Path:
    raw = write_phantom_case(tmp_path / "raw")
    out = tmp_path / "cases" / "phantom"
    preprocess_case(raw, out, load_labelmap("abdomen"))
    return out


def test_synthetic_prediction_written_with_provenance(case: Path) -> None:
    rec = run_segmentation(case, "synthetic")
    out = prediction_dir(case, "synthetic")
    pred, ref = nib.load(out / "labels.nii.gz"), nib.load(case / "labels.nii.gz")
    assert pred.shape == ref.shape and np.allclose(pred.affine, ref.affine)
    assert rec["model"]["synthetic"] is True and rec["git"]["commit"]
    assert rec["outputs"][0]["path"] == "predictions/synthetic/labels.nii.gz"
    ag = rec["agreement"]
    assert "not ground truth" in ag["note"]
    rows = {r["name"]: r for r in ag["structures"]}
    assert len(rows) == 5 and ag["summary"]["missed"] == [list(rows)[-1]]
    for r in rows.values():
        if r["status"] == "both":
            assert 0.5 < r["dice"] < 1.0 and r["hd95_mm"] > 0
    assert [p["id"] for p in list_predictions(case)] == ["synthetic"]


def test_unknown_or_unsafe_model(case: Path) -> None:
    with pytest.raises(SegmentationError, match="unknown model"):
        run_segmentation(case, "nope")
    with pytest.raises(SegmentationError, match="bad model id"):
        prediction_dir(case, "../x")


def _fake_totalsegmentator(monkeypatch: pytest.MonkeyPatch, case: Path, shift: int) -> None:
    ref = nib.load(case / "labels.nii.gz")
    ours = {lbl.name: lbl.id for lbl in load_labelmap("abdomen").labels}
    ts_ids = {"liver": 5, "spleen": 1, "kidney_left": 3, "kidney_right": 2}
    data = np.asarray(ref.dataobj)
    ts = np.zeros(data.shape, dtype=np.uint8)
    for name, tid in ts_ids.items():
        ts[data == ours[name]] = tid
    ts = np.roll(ts, shift, axis=2)

    def totalsegmentator(img: nib.Nifti1Image, out: None, **kw: object) -> nib.Nifti1Image:
        assert kw["fast"] is True and kw["ml"] is True and kw["device"] == "cpu"
        return nib.Nifti1Image(ts, ref.affine)

    api = types.ModuleType("totalsegmentator.python_api")
    api.totalsegmentator = totalsegmentator  # type: ignore[attr-defined]
    m2b = types.ModuleType("totalsegmentator.map_to_binary")
    m2b.class_map = {"total": {v: k for k, v in ts_ids.items()}}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "totalsegmentator", types.ModuleType("totalsegmentator"))
    monkeypatch.setitem(sys.modules, "totalsegmentator.python_api", api)
    monkeypatch.setitem(sys.modules, "totalsegmentator.map_to_binary", m2b)


def test_totalsegmentator_adapter_maps_class_ids(
    case: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_totalsegmentator(monkeypatch, case, shift=0)
    rec = run_segmentation(case, "totalsegmentator-fast")
    rows = {r["name"]: r for r in rec["agreement"]["structures"]}
    assert rows["liver"]["dice"] == 1.0 and rows["spleen"]["dice"] == 1.0
    (other,) = [n for n in rows if n not in {"liver", "spleen", "kidney_left", "kidney_right"}]
    assert rows[other]["status"] == "missed"
    assert other in rec["model"]["unmapped_labels"]


def test_cli_segment_and_agreement(case: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["segment", str(case), "--model", "synthetic"])
    assert r.exit_code == 0, r.output
    assert "Dice" in r.output and "not ground truth" in r.output
    r = runner.invoke(app, ["agreement", str(case), "--model", "synthetic"])
    assert r.exit_code == 0 and "HD95" in r.output
    r = runner.invoke(app, ["segment", str(case), "--model", "nope"])
    assert r.exit_code == 1


def test_prediction_json_is_valid(case: Path) -> None:
    run_segmentation(case, "synthetic")
    rec = json.loads((prediction_dir(case, "synthetic") / "prediction.json").read_text())
    assert rec["step"] == "segment" and rec["runtime_s"] >= 0


def test_monai_models_registered_with_licence() -> None:
    from anatomy_portal.segment import MODELS

    assert MODELS["monai-wholebody"].licence == "Apache-2.0"
    assert MODELS["monai-wholebody-lowres"].licence == "Apache-2.0"


def test_monai_missing_bundle_is_clear_error(
    case: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANATOMY_PORTAL_MONAI_BUNDLE", str(tmp_path / "no-bundle"))
    with pytest.raises(SegmentationError, match=r"MONAI|missing"):
        run_segmentation(case, "monai-wholebody")
    assert not prediction_dir(case, "monai-wholebody").exists()


def test_slab_argmax_matches_single_pass() -> None:
    torch = pytest.importorskip("torch")
    inferers = pytest.importorskip("monai.inferers")
    from anatomy_portal.segment import slab_argmax

    torch.manual_seed(0)
    net = torch.nn.Conv3d(1, 4, kernel_size=1).eval()
    x = torch.randn(1, 10, 9, 37)
    inferer = inferers.SlidingWindowInferer(roi_size=(8, 8, 8), overlap=0.25, mode="gaussian")
    with torch.inference_mode():
        full = net(x[None])[0].argmax(0)
    slab = slab_argmax(x, net, inferer, core=8, margin=3)
    assert slab.shape == full.shape
    assert torch.equal(slab.long(), full)


def test_reference_note_follows_reference_kind() -> None:
    from anatomy_portal.agreement import AGREEMENT_NOTE, MANUAL_NOTE, reference_note

    assert reference_note("manual") == MANUAL_NOTE and "manual" in MANUAL_NOTE
    assert reference_note("model") == reference_note("unverified") == AGREEMENT_NOTE
