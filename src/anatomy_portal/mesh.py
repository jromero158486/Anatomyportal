"""Build SurfaceNets organ meshes in LPS millimetres.

meshes.json stores per-label metadata and byte offsets into meshes.bin.gz:
float32 positions and normals, followed by uint32 triangle indices.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPolyData
from vtkmodules.vtkFiltersCore import (
    vtkCleanPolyData,
    vtkMassProperties,
    vtkPolyDataNormals,
    vtkQuadricDecimation,
    vtkSurfaceNets3D,
    vtkTriangleFilter,
)

from anatomy_portal.geometry import FloatArray, geometry_of
from anatomy_portal.io import load_nifti
from anatomy_portal.provenance import file_entries, write_run_record

RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0])


def _surface(mask: np.ndarray, *, smoothing_iterations: int) -> vtkPolyData:
    """Closed surface of a binary mask in voxel index coordinates."""
    img = vtkImageData()
    img.SetDimensions(*mask.shape)
    img.GetPointData().SetScalars(numpy_to_vtk(mask.ravel(order="F").astype(np.uint8), deep=True))
    nets = vtkSurfaceNets3D()
    nets.SetInputData(img)
    nets.SetLabel(0, 1)
    nets.SetOutputMeshTypeToTriangles()
    nets.SetSmoothing(smoothing_iterations > 0)
    nets.SetNumberOfIterations(max(smoothing_iterations, 1))
    nets.Update()
    out = vtkPolyData()
    out.DeepCopy(nets.GetOutput())
    return out


def _decimate(poly: vtkPolyData, max_triangles: int) -> vtkPolyData:
    n = poly.GetNumberOfCells()
    if n <= max_triangles:
        return poly
    dec = vtkQuadricDecimation()
    dec.SetInputData(poly)
    dec.SetTargetReduction(1.0 - max_triangles / n)
    dec.VolumePreservationOn()
    dec.Update()
    return dec.GetOutput()  # type: ignore[no-any-return]


def _to_world(poly: vtkPolyData, index_to_lps: FloatArray, origin_ijk: np.ndarray) -> vtkPolyData:
    pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64) + origin_ijk
    world = pts @ index_to_lps[:3, :3].T + index_to_lps[:3, 3]
    points = vtkPoints()
    points.SetData(numpy_to_vtk(world.astype(np.float32), deep=True))
    out = vtkPolyData()
    out.SetPoints(points)
    out.SetPolys(poly.GetPolys())
    tri = vtkTriangleFilter()
    tri.SetInputData(out)
    clean = vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.PointMergingOff()
    normals = vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()
    return normals.GetOutput()  # type: ignore[no-any-return]


def _mesh_volume_ml(poly: vtkPolyData) -> float:
    mp = vtkMassProperties()
    mp.SetInputData(poly)
    mp.Update()
    return float(mp.GetVolume()) / 1000.0


def build_meshes(
    case_dir: Path,
    *,
    smoothing_iterations: int = 16,
    max_triangles: int = 60_000,
) -> dict[str, object]:
    """Mesh every present label of `case_dir/labels.nii.gz`; write meshes.json + meshes.bin.gz."""
    lbl_img = load_nifti(case_dir / "labels.nii.gz")
    labels = np.asarray(lbl_img.dataobj).astype(np.uint8)
    geom = geometry_of(lbl_img)
    index_to_lps = np.eye(4)
    index_to_lps[:3, :] = RAS_TO_LPS @ geom.affine[:3, :]
    meta = json.loads((case_dir / "labels.json").read_text())["labels"]

    blob = bytearray()
    entries: list[dict[str, object]] = []
    for lbl in meta:
        mask = labels == lbl["id"]
        if not mask.any():
            continue
        idx = np.argwhere(mask)
        lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
        crop = np.pad(mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], 1)
        poly = _surface(crop, smoothing_iterations=smoothing_iterations)
        poly = _to_world(_decimate(poly, max_triangles), index_to_lps, lo - 1.0)
        pos = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
        nrm = vtk_to_numpy(poly.GetPointData().GetNormals()).astype(np.float32)
        tris = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.uint32)
        centroid = idx.mean(axis=0) @ index_to_lps[:3, :3].T + index_to_lps[:3, 3]
        bbox = np.array([lo, hi - 1], dtype=np.float64) @ index_to_lps[:3, :3].T
        bbox += index_to_lps[:3, 3]
        offset = len(blob)
        for arr in (pos, nrm, tris):
            blob += arr.tobytes()
        entries.append(
            {
                "id": lbl["id"],
                "name": lbl["name"],
                "color": lbl["color"],
                "offset": offset,
                "points": int(pos.shape[0]),
                "triangles": int(tris.size // 3),
                "centroid_lps": [round(float(v), 3) for v in centroid],
                "bbox_lps": [
                    [round(float(v), 3) for v in bbox.min(0)],
                    [round(float(v), 3) for v in bbox.max(0)],
                ],
                "voxel_volume_ml": round(float(mask.sum()) * geom.voxel_volume_mm3 / 1000.0, 3),
                "mesh_volume_ml": round(_mesh_volume_ml(poly), 3),
            }
        )

    manifest: dict[str, object] = {
        "space": "LPS",
        "units": "mm",
        "layout": "per mesh: float32 positions[n*3], float32 normals[n*3], uint32 indices[t*3]",
        "file": "meshes.bin.gz",
        "meshes": entries,
    }
    with gzip.open(case_dir / "meshes.bin.gz", "wb", compresslevel=6) as fh:
        fh.write(bytes(blob))
    (case_dir / "meshes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_run_record(
        case_dir / "mesh_record.json",
        {
            "step": "mesh",
            "parameters": {
                "algorithm": "vtkSurfaceNets3D + vtkQuadricDecimation",
                "smoothing_iterations": smoothing_iterations,
                "max_triangles": max_triangles,
                "space": "LPS",
            },
            "inputs": file_entries([case_dir / "labels.nii.gz"], case_dir),
            "outputs": file_entries(
                [case_dir / "meshes.bin.gz", case_dir / "meshes.json"], case_dir
            ),
        },
    )
    return manifest
