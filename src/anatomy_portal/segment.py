"""Run segmentation models and save predictions with provenance.

<case>/predictions/<model>/labels.nii.gz    uint8, case grid, abdomen label ids
<case>/predictions/<model>/prediction.json  provenance, runtime, agreement
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from anatomy_portal.agreement import label_agreement, reference_note, summarise
from anatomy_portal.geometry import affines_close, geometry_of
from anatomy_portal.io import load_nifti
from anatomy_portal.provenance import file_entries, write_run_record
from anatomy_portal.registry import LabelMap, default_data_dir, load_labelmap, reference_kind

MODEL_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")


class SegmentationError(RuntimeError):
    pass


Adapter = Callable[
    [nib.Nifti1Image, nib.Nifti1Image, LabelMap, str], tuple[np.ndarray, dict[str, Any]]
]


@dataclass(frozen=True)
class Model:
    id: str
    title: str
    licence: str
    run: Adapter
    synthetic: bool = False


def _synthetic(
    ct: nib.Nifti1Image, ref: nib.Nifti1Image, labelmap: LabelMap, device: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic fake 'model' for tests: perturbs the reference masks.

    Odd labels shift one voxel along axis 0, even labels lose their top fifth along axis 2, and
    the last present label is dropped (a simulated miss).
    """
    del ct, device
    ref_data = np.asarray(ref.dataobj, dtype=np.uint8)
    out = np.zeros_like(ref_data)
    present = [lbl for lbl in labelmap.labels if (ref_data == lbl.id).any()]
    for i, lbl in enumerate(present):
        m = ref_data == lbl.id
        if i == len(present) - 1 and len(present) > 1:
            continue
        if lbl.id % 2:
            m = np.roll(m, 1, axis=0)
        else:
            zs = np.nonzero(m.any(axis=(0, 1)))[0]
            m[:, :, zs[-max(1, len(zs) // 5) :]] = False
        out[m & (out == 0)] = lbl.id
    return out, {"note": "synthetic perturbation of the reference masks; not a model"}


def _totalsegmentator_fast(
    ct: nib.Nifti1Image, ref: nib.Nifti1Image, labelmap: LabelMap, device: str
) -> tuple[np.ndarray, dict[str, Any]]:
    # Keep downloaded weights in the configured data directory.
    os.environ.setdefault(
        "TOTALSEG_HOME_DIR", str(default_data_dir() / "models" / "totalsegmentator")
    )
    try:
        from totalsegmentator.map_to_binary import class_map
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SegmentationError("TotalSegmentator is not installed (uv sync --extra seg)") from e
    seg = totalsegmentator(
        ct, None, ml=True, fast=True, task="total", device=device, quiet=True, skip_saving=True
    )
    seg = nib.as_closest_canonical(seg)
    data = np.asarray(seg.dataobj).astype(np.int32)
    if data.shape != ref.shape or not affines_close(np.asarray(seg.affine), ref.affine):
        raise SegmentationError("TotalSegmentator output is not on the case grid")
    by_name = {name: int(i) for i, name in class_map["total"].items()}
    out = np.zeros(data.shape, dtype=np.uint8)
    missing = []
    for lbl in labelmap.labels:
        if lbl.name in by_name:
            out[data == by_name[lbl.name]] = lbl.id
        else:
            missing.append(lbl.name)
    return out, {
        "package": "TotalSegmentator",
        "package_version": _version("TotalSegmentator"),
        "task": "total",
        "mode": "fast (3 mm, Dataset297 v2.0.0-weights)",
        "device": device,
        "unmapped_labels": missing,
    }


def monai_bundle_dir() -> Path:
    return Path(
        os.environ.get(
            "ANATOMY_PORTAL_MONAI_BUNDLE",
            default_data_dir() / "models" / "monai" / "wholeBody_ct_segmentation",
        )
    )


def slab_argmax(x: Any, net: Any, inferer: Any, core: int = 128, margin: int = 48) -> Any:
    """Sliding-window argmax over z-slabs; caps the 105-channel logit buffer in CPU RAM."""
    import torch

    depth = x.shape[-1]
    out = torch.zeros(x.shape[1:], dtype=torch.int16)
    for c0 in range(0, depth, core):
        c1 = min(depth, c0 + core)
        z0, z1 = max(0, c0 - margin), min(depth, c1 + margin)
        with torch.inference_mode():
            logits = inferer(x[None, ..., z0:z1], net)
        out[..., c0:c1] = logits[0].argmax(0)[..., c0 - z0 : c1 - z0].to(torch.int16).cpu()
    return out


def _monai_wholebody(highres: bool) -> Adapter:
    return lambda ct, ref, labelmap, device: _monai_wholebody_run(
        ct, ref, labelmap, device, highres
    )


def _monai_wholebody_run(
    ct: nib.Nifti1Image, ref: nib.Nifti1Image, labelmap: LabelMap, device: str, highres: bool
) -> tuple[np.ndarray, dict[str, Any]]:
    """MONAI bundle wholeBody_ct_segmentation, following its inference.json."""
    try:
        import torch
        from monai.data import MetaTensor
        from monai.inferers import SlidingWindowInferer
        from monai.networks.nets import SegResNet
        from monai.transforms import (
            Compose,
            EnsureChannelFirstd,
            EnsureTyped,
            Invertd,
            LoadImaged,
            NormalizeIntensityd,
            Orientationd,
            ScaleIntensityd,
            Spacingd,
        )
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SegmentationError("MONAI is not installed (uv sync --extra seg)") from e
    bundle = monai_bundle_dir()
    weights = bundle / "models" / ("model.pt" if highres else "model_lowres.pt")
    mm = 1.5 if highres else 3.0
    if not weights.exists():
        raise SegmentationError(
            f"missing {weights}: python -m monai.bundle download "
            f"--name wholeBody_ct_segmentation --bundle_dir {bundle.parent}"
        )
    meta = json.loads((bundle / "configs" / "metadata.json").read_text())
    channel_def = meta["network_data_format"]["outputs"]["pred"]["channel_def"]
    channels = {name: int(i) for i, name in channel_def.items()}
    dev = torch.device("cuda" if device == "gpu" and torch.cuda.is_available() else "cpu")
    net = SegResNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=len(channels),
        init_filters=32,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    )
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.to(dev).eval()
    pre = Compose(
        [
            LoadImaged("image"),
            EnsureTyped("image"),
            EnsureChannelFirstd("image"),
            Orientationd("image", axcodes="RAS"),
            Spacingd("image", pixdim=(mm, mm, mm), mode="bilinear"),
            NormalizeIntensityd("image", nonzero=True),
            ScaleIntensityd("image", minv=-1.0, maxv=1.0),
        ]
    )
    inferer = SlidingWindowInferer(
        roi_size=(96, 96, 96),
        sw_batch_size=1,
        overlap=0.25,
        padding_mode="replicate",
        mode="gaussian",
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ct.nii.gz"
        nib.save(ct, path)
        item = pre({"image": str(path)})
        labels = slab_argmax(item["image"].to(dev), net, inferer)
        item["pred"] = MetaTensor(labels[None], meta=item["image"].meta)
        item = Invertd(keys="pred", transform=pre, orig_keys="image", nearest_interp=True)(item)
    data = np.asarray(item["pred"][0].cpu().numpy()).astype(np.int32)
    if data.shape != ref.shape:
        raise SegmentationError(f"MONAI output {data.shape} is not on the case grid {ref.shape}")
    out = np.zeros(data.shape, dtype=np.uint8)
    missing = []
    for lbl in labelmap.labels:
        if lbl.name in channels:
            out[data == channels[lbl.name]] = lbl.id
        else:
            missing.append(lbl.name)
    return out, {
        "package": "monai",
        "package_version": _version("monai"),
        "bundle": "wholeBody_ct_segmentation",
        "bundle_version": meta.get("version"),
        "mode": f"{'highres' if highres else 'lowres'} ({mm} mm, {weights.name}), "
        "sliding window 96^3, overlap 0.25, gaussian",
        "deviation_from_bundle": "z-slab inference (128-voxel core, 48-voxel margin) to cap CPU "
        "RAM; fp32 on CPU instead of AMP",
        "weights": file_entries([weights], bundle)[0],
        "device": str(dev),
        "torch_threads": torch.get_num_threads(),
        "unmapped_labels": missing,
    }


def _version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


MODELS: dict[str, Model] = {
    m.id: m
    for m in (
        Model("synthetic", "Synthetic perturbation (test only)", "n/a", _synthetic, True),
        Model(
            "totalsegmentator-fast",
            "TotalSegmentator total --fast",
            "Apache-2.0",
            _totalsegmentator_fast,
        ),
        Model(
            "monai-wholebody",
            "MONAI wholeBody_ct_segmentation (1.5 mm)",
            "Apache-2.0",
            _monai_wholebody(highres=True),
        ),
        Model(
            "monai-wholebody-lowres",
            "MONAI wholeBody_ct_segmentation (3 mm)",
            "Apache-2.0",
            _monai_wholebody(highres=False),
        ),
    )
}


def prediction_dir(case_dir: Path, model_id: str) -> Path:
    if not MODEL_ID.match(model_id):
        raise SegmentationError(f"bad model id {model_id!r}")
    return case_dir / "predictions" / model_id


def compare(case_dir: Path, model_id: str, labelmap: LabelMap) -> dict[str, Any]:
    ref = load_nifti(case_dir / "labels.nii.gz")
    pred = load_nifti(prediction_dir(case_dir, model_id) / "labels.nii.gz")
    if pred.shape != ref.shape or not affines_close(np.asarray(pred.affine), ref.affine):
        raise SegmentationError("prediction is not on the case reference grid")
    rows = label_agreement(
        np.asarray(ref.dataobj, dtype=np.uint8),
        np.asarray(pred.dataobj, dtype=np.uint8),
        geometry_of(ref).spacing,
        labelmap.labels,
    )
    labels = json.loads((case_dir / "labels.json").read_text())["labels"]
    absent = [lbl["name"] for lbl in labels if lbl.get("status") == "absent"]
    note = reference_note(reference_kind(case_dir))
    return {"note": note, "summary": summarise(rows, absent), "structures": rows}


def run_segmentation(
    case_dir: Path, model_id: str, *, labelmap: LabelMap | None = None, device: str = "cpu"
) -> dict[str, Any]:
    if model_id not in MODELS:
        raise SegmentationError(f"unknown model {model_id!r}; known: {sorted(MODELS)}")
    model = MODELS[model_id]
    labelmap = labelmap or load_labelmap(
        json.loads((case_dir / "labels.json").read_text())["labelmap"]
    )
    ct = load_nifti(case_dir / "ct.nii.gz")
    ref = load_nifti(case_dir / "labels.nii.gz")
    t0 = time.perf_counter()
    data, details = model.run(ct, ref, labelmap, device)
    runtime = time.perf_counter() - t0

    out = prediction_dir(case_dir, model_id)
    out.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data.astype(np.uint8), ref.affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, out / "labels.nii.gz")
    agreement = compare(case_dir, model_id, labelmap)
    record: dict[str, Any] = {
        "step": "segment",
        "model": {
            "id": model.id,
            "title": model.title,
            "licence": model.licence,
            "synthetic": model.synthetic,
            **details,
        },
        "runtime_s": round(runtime, 2),
        "agreement": agreement,
        "inputs": file_entries([case_dir / "ct.nii.gz"], case_dir),
        "outputs": file_entries([out / "labels.nii.gz"], case_dir),
    }
    write_run_record(out / "prediction.json", record)
    stored: dict[str, Any] = json.loads((out / "prediction.json").read_text())
    return stored


def pseudo_label(
    raw_case_dir: Path, model_id: str, labelmap: LabelMap, *, device: str = "cpu"
) -> dict[str, Any]:
    """Segment an unlabelled raw case and write ``segmentations/<name>.nii.gz`` for preprocessing.

    The masks are model output (a pseudo reference, not ground truth); comparisons against them
    are agreement only.
    """
    if model_id not in MODELS or MODELS[model_id].synthetic:
        raise SegmentationError(f"pseudo-labelling needs a real model, not {model_id!r}")
    model = MODELS[model_id]
    ct = nib.as_closest_canonical(load_nifti(raw_case_dir / "ct.nii.gz"))
    t0 = time.perf_counter()
    data, details = model.run(ct, ct, labelmap, device)
    runtime = time.perf_counter() - t0
    seg = raw_case_dir / "segmentations"
    seg.mkdir(exist_ok=True)
    written = []
    for lbl in labelmap.labels:
        mask = nib.Nifti1Image((data == lbl.id).astype(np.uint8), ct.affine)
        mask.header.set_xyzt_units("mm")
        nib.save(mask, seg / f"{lbl.name}.nii.gz")
        written.append(seg / f"{lbl.name}.nii.gz")
    record: dict[str, Any] = {
        "step": "pseudo-label",
        "note": "Model-generated reference masks, not ground truth.",
        "model": {"id": model.id, "title": model.title, "licence": model.licence, **details},
        "runtime_s": round(runtime, 2),
        "inputs": file_entries([raw_case_dir / "ct.nii.gz"], raw_case_dir),
        "outputs": file_entries(written, raw_case_dir),
    }
    write_run_record(raw_case_dir / "pseudo_labels.json", record)
    return record


def list_predictions(case_dir: Path) -> list[dict[str, Any]]:
    root = case_dir / "predictions"
    if not root.exists():
        return []
    out = []
    for p in sorted(root.glob("*/prediction.json")):
        if MODEL_ID.match(p.parent.name) and (p.parent / "labels.nii.gz").exists():
            rec = json.loads(p.read_text())
            out.append(
                {
                    "id": p.parent.name,
                    "model": rec["model"],
                    "runtime_s": rec["runtime_s"],
                    "agreement": rec["agreement"],
                }
            )
    return out
