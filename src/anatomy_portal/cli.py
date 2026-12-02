"""Command-line entry point: `anatomy-portal --help`."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from anatomy_portal.cryo import fetch_cryo, synthetic_cryo
from anatomy_portal.evaluate import SPARSE_METHODS, EvaluationError, run_evaluation
from anatomy_portal.fetch import (
    NotApprovedError,
    case_modality_of,
    case_subject_of,
    fetch_cases,
    list_cases,
)
from anatomy_portal.mesh import build_meshes
from anatomy_portal.phantom import write_phantom_case
from anatomy_portal.preprocess import mask_paths, preprocess_case
from anatomy_portal.registry import default_data_dir, load_labelmap, load_registry
from anatomy_portal.segment import (
    MODELS,
    SegmentationError,
    compare,
    pseudo_label,
    run_segmentation,
)
from anatomy_portal.site import ExportError, export_static
from anatomy_portal.validate import Status, validate_case
from anatomy_portal.vhp import fetch_vhp

app = typer.Typer(no_args_is_help=True, add_completion=False)
MARK = {Status.PASS: "ok  ", Status.WARN: "WARN", Status.FAIL: "FAIL"}


@app.command()
def datasets() -> None:
    """List registered datasets, licences and approval status."""
    for d in load_registry().datasets:
        state = "approved" if d.approved else "NOT approved"
        typer.echo(f"{d.id:30s} {d.licence:26s} {d.archive_bytes / 1e9:6.2f} GB  {state}")


@app.command()
def phantom(
    out: Path,
    axcodes: str = typer.Option("RAS", help="Voxel axis orientation, e.g. LPS or LPI."),
    modality: str = typer.Option("CT", help="CT, or MRI for a synthetic MR-like signal."),
) -> None:
    """Write a synthetic abdominal phantom case (ct.nii.gz + segmentations/)."""
    write_phantom_case(out, axcodes=axcodes, modality=modality.upper())
    typer.echo(f"wrote {out}")


@app.command()
def validate(
    case_dir: Path,
    labelmap: str = "abdomen",
    json_out: Path | None = typer.Option(None, "--json"),
) -> None:
    """Check geometry (spacing, affine, orientation, ITK agreement), HU range and masks."""
    report = validate_case(case_dir / "ct.nii.gz", mask_paths(case_dir, load_labelmap(labelmap)))
    for c in report.checks:
        typer.echo(f"[{MARK[c.status]}] {c.name:28s} {c.detail}")
    if json_out:
        json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    raise typer.Exit(0 if report.ok else 1)


@app.command("list-cases")
def list_cases_cmd(dataset: str = "totalsegmentator_small_v201", study: str = "") -> None:
    """List cases of a remote archive by reading only its index and meta.csv."""
    for c in list_cases(load_registry().get(dataset)):
        st = c.meta.get("study_type", "")
        if study in st:
            typer.echo(
                f"{c.case_id}  {c.compressed_bytes / 1e6:6.1f} MB  {c.meta.get('split', ''):5s} "
                f"{st:40s} {c.meta.get('pathology', '')}"
            )


@app.command()
def fetch(
    dataset: str = "totalsegmentator_small_v201",
    case: list[str] = typer.Option(None, help="Case id; repeat. Defaults to the registry list."),
    max_mb: float = typer.Option(..., help="Hard download cap in MB."),
    labelmap: str = "abdomen",
    out: Path | None = None,
    from_zip: Path | None = typer.Option(
        None, help="Read an already downloaded archive (size/sha256 checked against the registry)."
    ),
) -> None:
    """Download only the selected cases (CT + label-map masks) of an approved dataset."""
    ds = load_registry().get(dataset)
    out = out or default_data_dir() / "raw" / ds.id
    if ds.layout == "vhp":
        if not ds.approved:
            raise NotApprovedError(f"{ds.id} is not approved for download")
        budget = int(max_mb * 1e6)
        for c in case or ds.default_cases:
            typer.echo(f"wrote {fetch_vhp(ds, c, out, max_bytes=budget)}")
        return
    written = fetch_cases(
        ds,
        case or ds.default_cases,
        load_labelmap(labelmap),
        out,
        max_bytes=int(max_mb * 1e6),
        local_zip=from_zip,
    )
    typer.echo(f"wrote {len(written)} files to {out}")


@app.command()
def preprocess(
    case_dir: Path,
    out: Path,
    labelmap: str = "abdomen",
    spacing: float | None = typer.Option(None, help="Isotropic output spacing in mm."),
    dataset: str | None = typer.Option(None, help="Registry id of the source dataset."),
    modality: str | None = typer.Option(
        None, help="CT or MRI. Default: from the dataset case id (AMOS >= 500, L2R _mr), else CT."
    ),
    subject: str | None = typer.Option(
        None, help="Patient id shared with the other-modality case [from the dataset case id]."
    ),
) -> None:
    """Reorient to RAS+, merge masks into one label volume, write labels.json + run record."""
    source: dict[str, object] | None = {"subject": subject} if subject else None
    if dataset:
        ds = load_registry().get(dataset)
        source = {"dataset": ds.id, "licence": ds.licence, "case": case_dir.name}
        if subject := subject or case_subject_of(ds, case_dir.name):
            source["subject"] = subject
        modality = modality or case_modality_of(ds, case_dir.name)
    res = preprocess_case(
        case_dir,
        out,
        load_labelmap(labelmap),
        spacing_mm=spacing,
        source=source,
        modality=(modality or "CT").upper(),
    )
    for c in res.report.checks:
        typer.echo(f"[{MARK[c.status]}] {c.name:28s} {c.detail}")
    present = [lbl for lbl in res.labels if lbl["status"] == "present"]
    typer.echo(f"{len(present)} structures present, overlap voxels {res.overlap_voxels}")
    raise typer.Exit(0 if res.report.ok else 1)


@app.command()
def mesh(
    case_dir: Path,
    smoothing: int = typer.Option(16, help="SurfaceNets smoothing iterations (0 = none)."),
    max_triangles: int = typer.Option(60_000, help="Decimate meshes above this size."),
) -> None:
    """Build per-organ surface meshes (LPS mm) for a preprocessed case."""
    manifest = build_meshes(case_dir, smoothing_iterations=smoothing, max_triangles=max_triangles)
    meshes = manifest["meshes"]
    assert isinstance(meshes, list)
    for m in meshes:
        typer.echo(
            f"{m['name']:34s} {m['triangles']:7d} tris  voxels {m['voxel_volume_ml']:8.1f} mL"
            f"  mesh {m['mesh_volume_ml']:8.1f} mL"
        )


def _print_agreement(agreement: dict[str, object]) -> None:
    rows = agreement["structures"]
    assert isinstance(rows, list)
    for r in rows:
        hd = "   n/a" if r["hd95_mm"] is None else f"{r['hd95_mm']:6.1f}"
        typer.echo(
            f"{r['name']:30s} Dice {r['dice']:.3f}  HD95 {hd} mm  "
            f"ref {r['reference_ml']:8.1f} mL  pred {r['prediction_ml']:8.1f} mL  {r['status']}"
        )
    typer.echo(f"summary: {agreement['summary']}")
    typer.echo(str(agreement["note"]))


@app.command()
def segment(
    case_dir: Path,
    model: str = typer.Option(..., help=f"One of: {', '.join(sorted(MODELS))}."),
    device: str = typer.Option("cpu", help="cpu, gpu or mps (TotalSegmentator)."),
) -> None:
    """Predict masks for a preprocessed case; store them with provenance and agreement."""
    try:
        rec = run_segmentation(case_dir, model, device=device)
    except SegmentationError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"{model}: {rec['runtime_s']} s")
    _print_agreement(rec["agreement"])


@app.command("pseudo-label")
def pseudo_label_cmd(
    raw_case_dir: Path,
    model: str = typer.Option("totalsegmentator-fast"),
    labelmap: str = "abdomen",
    device: str = "cpu",
) -> None:
    """Write model masks for an unlabelled raw case (a pseudo reference, not ground truth)."""
    try:
        rec = pseudo_label(raw_case_dir, model, load_labelmap(labelmap), device=device)
    except SegmentationError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"{model}: {rec['runtime_s']} s, {len(rec['outputs'])} masks")


@app.command()
def agreement(case_dir: Path, model: str = typer.Option(...)) -> None:
    """Recompute agreement between a stored prediction and the reference masks."""
    labelmap = load_labelmap(json.loads((case_dir / "labels.json").read_text())["labelmap"])
    _print_agreement(compare(case_dir, model, labelmap))


@app.command()
def evaluate(
    cases: list[Path],
    organ: list[str] = typer.Option(["liver", "spleen", "pancreas"], help="Organs to score."),
    k: list[int] = typer.Option([2, 3, 5, 10], help="Annotated axial slices per organ."),
    method: list[str] = typer.Option(
        list(SPARSE_METHODS), help="nearest, sdf, random-walker or model:<prediction id>."
    ),
    name: str = typer.Option("default", help="Run name."),
    root: Path | None = typer.Option(None, help="Evaluations directory [<data>/evaluations]."),
    seed: int = 0,
) -> None:
    """Compare sparse-slice propagation, volumetric and automatic methods against references."""
    out = (root or default_data_dir() / "evaluations") / name
    try:
        res = run_evaluation(cases, organ, k, method, out, seed=seed)
    except EvaluationError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo((out / "report.txt").read_text(encoding="utf-8"))
    typer.echo(f"{res['runtime_s']} s -> {out}")


@app.command()
def cryo(
    case_dir: Path,
    count: int = typer.Option(16, help="Cryosections to fetch, spread over the CT range."),
    max_mb: float = typer.Option(100.0, help="Hard download cap in MB."),
    synthetic: bool = typer.Option(False, help="Label-coloured test images (no download)."),
    cache: Path | None = None,
) -> None:
    """Fetch Visible Human cryosections at CT slice numbers and align them to the CT slices."""
    if synthetic:
        typer.echo(f"wrote {synthetic_cryo(case_dir)}")
        return
    ds = load_registry().get("visible_human_male")
    if not ds.approved:
        raise NotApprovedError(f"{ds.id} is not approved for download")
    cache = cache or default_data_dir() / "raw" / ds.id / ".vhp"
    typer.echo(f"wrote {fetch_cryo(case_dir, cache, count=count, max_bytes=int(max_mb * 1e6))}")


@app.command("export-static")
def export_static_cmd(
    out: Path,
    data: Path = typer.Option(None, help="Processed cases (default: <data dir>/processed)."),
    web: Path = typer.Option(Path("web/dist-static"), help="Output of `npm run build:static`."),
    case: list[str] = typer.Option(None, help="Case id; repeat. Defaults to all cases."),
) -> None:
    """Write a static, API-free demo site with only redistributable cases and data notices."""
    data = data or default_data_dir() / "processed"
    try:
        rec = export_static(data, out, web, cases=case or None)
    except ExportError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    total = sum(int(f["bytes"]) for f in rec["outputs"])
    typer.echo(f"wrote {len(rec['cases'])} cases, {total / 1e6:.1f} MB of data to {out}")


@app.command()
def prepare_demo(
    data: Path = typer.Option(None, help="Data directory; defaults to ANATOMY_PORTAL_DATA."),
) -> None:
    """Download, validate and cache a real CT case and its organ meshes."""
    from anatomy_portal.demo import prepare_demo as prepare

    prepare(data or default_data_dir())


@app.command()
def serve(
    data: Path = typer.Option(None, help="Directory of processed cases."),
    web: Path = typer.Option(Path("web/dist"), help="Built web viewer to serve at /."),
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Serve processed cases (and the built viewer) over HTTP."""
    import uvicorn

    from anatomy_portal.server import create_app

    uvicorn.run(create_app(data or default_data_dir() / "processed", web), host=host, port=port)
