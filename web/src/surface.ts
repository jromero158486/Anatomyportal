// Live surface for an edited mask: crop → marching cubes (vtk.js) → world transform.
import vtkDataArray from "@kitware/vtk.js/Common/Core/DataArray";
import vtkImageData from "@kitware/vtk.js/Common/DataModel/ImageData";
import vtkPolyDataNormals from "@kitware/vtk.js/Filters/Core/PolyDataNormals";
import vtkImageMarchingCubes from "@kitware/vtk.js/Filters/General/ImageMarchingCubes";

export type Vec3 = [number, number, number];
export type Surface = {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  /** Enclosed volume of the triangle mesh (divergence theorem), mL. */
  meshMl: number;
};

/** Row-major 4×4 index→world matrix. */
export type Affine = readonly number[];

function bbox(mask: ArrayLike<number>, [nx, ny]: Vec3): [Vec3, Vec3] | null {
  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-1, -1, -1];
  for (let p = 0; p < mask.length; p++) {
    if (!(mask[p] > 0)) continue;
    const i = p % nx;
    const j = Math.floor(p / nx) % ny;
    const k = Math.floor(p / (nx * ny));
    if (i < lo[0]) lo[0] = i;
    if (j < lo[1]) lo[1] = j;
    if (k < lo[2]) lo[2] = k;
    if (i > hi[0]) hi[0] = i;
    if (j > hi[1]) hi[1] = j;
    if (k > hi[2]) hi[2] = k;
  }
  return hi[0] < 0 ? null : [lo, hi];
}

export type Crop = { crop: Float32Array<ArrayBuffer>; lo: Vec3; size: Vec3 };

/** Binary crop of the mask's bounding box plus a 2-voxel empty margin, so every surface closes. */
export function cropMask(mask: ArrayLike<number>, dims: Vec3): Crop | null {
  const box = bbox(mask, dims);
  if (!box) return null;
  const pad = 2;
  const lo = box[0].map((v) => v - pad) as Vec3;
  const size = box[1].map((v, a) => v - lo[a] + pad + 1) as Vec3;
  const crop = new Float32Array(size[0] * size[1] * size[2]);
  const [nx, ny, nz] = dims;
  for (let k = 0; k < size[2]; k++) {
    const gk = lo[2] + k;
    if (gk < 0 || gk >= nz) continue;
    for (let j = 0; j < size[1]; j++) {
      const gj = lo[1] + j;
      if (gj < 0 || gj >= ny) continue;
      for (let i = 0; i < size[0]; i++) {
        const gi = lo[0] + i;
        if (gi >= 0 && gi < nx && mask[gi + nx * (gj + ny * gk)] > 0) crop[i + size[0] * (j + size[1] * k)] = 1;
      }
    }
  }
  return { crop, lo, size };
}

export function surfaceFromMask(mask: ArrayLike<number>, dims: Vec3, affine: Affine): Surface | null {
  const c = cropMask(mask, dims);
  if (!c) return null;
  const { crop, lo, size } = c;
  const image = vtkImageData.newInstance();
  image.setDimensions(size);
  image.setOrigin(lo);
  image.setSpacing([1, 1, 1]);
  image.getPointData().setScalars(vtkDataArray.newInstance({ name: "m", values: crop }));
  const mc = vtkImageMarchingCubes.newInstance({ contourValue: 0.5, computeNormals: false, mergePoints: true });
  mc.setInputData(image);
  const poly = mc.getOutputData();
  const pts = poly.getPoints().getData() as Float32Array;
  if (!pts.length) return null;
  const m = affine;
  for (let p = 0; p < pts.length; p += 3) {
    const [i, j, k] = [pts[p], pts[p + 1], pts[p + 2]];
    pts[p] = m[0] * i + m[1] * j + m[2] * k + m[3];
    pts[p + 1] = m[4] * i + m[5] * j + m[6] * k + m[7];
    pts[p + 2] = m[8] * i + m[9] * j + m[10] * k + m[11];
  }
  poly.getPoints().modified();
  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const cells = poly.getPolys().getData() as Uint32Array;
  const tris = cells.length / 4;
  const indices = new Uint32Array(tris * 3);
  for (let t = 0; t < tris; t++) {
    // A mirroring affine flips winding; keep triangles outward-facing in world space.
    const [a, b, c] = [cells[4 * t + 1], cells[4 * t + 2], cells[4 * t + 3]];
    indices.set(det < 0 ? [a, c, b] : [a, b, c], 3 * t);
  }
  const cellArray = new Uint32Array(tris * 4);
  for (let t = 0; t < tris; t++) cellArray.set([3, indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]], 4 * t);
  poly.getPolys().setData(cellArray);
  const normals = vtkPolyDataNormals.newInstance({ computeCellNormals: false });
  normals.setInputData(poly);
  const out = normals.getOutputData();
  const n = out.getPointData().getNormals().getData() as Float32Array;
  return { positions: Float32Array.from(pts), normals: Float32Array.from(n), indices, meshMl: meshVolume(pts, indices) / 1000 };
}

export function meshVolume(p: ArrayLike<number>, idx: ArrayLike<number>): number {
  let v = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const [a, b, c] = [3 * idx[t], 3 * idx[t + 1], 3 * idx[t + 2]];
    v +=
      p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) -
      p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) +
      p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]);
  }
  return Math.abs(v) / 6;
}
