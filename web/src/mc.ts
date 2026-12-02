// Marching cubes on a scalar grid with the vtk.js case table, shared by the CPU, WebGL2 and WGSL paths.
// Output is a triangle soup in index space: 9 floats (3 vertices) per triangle.
import caseTable from "@kitware/vtk.js/Filters/General/ImageMarchingCubes/caseTable";
import { meshVolume, type Affine, type Surface, type Vec3 } from "./surface";
export type { Vec3 } from "./surface";

/** 16 edge ids per case, -1 terminated. */
export const TRI_TABLE = Int32Array.from({ length: 256 * 16 }, (_, n) => caseTable.getCase(n >> 4)[n & 15]);
/** Cube corner c sits at (c & 1, (c >> 1) & 1, c >> 2); edge e joins EDGE_A[e] and EDGE_B[e]. */
export const EDGE_A = [0, 1, 2, 0, 4, 5, 6, 4, 0, 1, 2, 3];
export const EDGE_B = [1, 3, 3, 2, 5, 7, 7, 6, 4, 5, 6, 7];
/** Case bit b tests corner VERT_MAP[b]. */
export const VERT_MAP = [0, 1, 3, 2, 4, 5, 7, 6];

const corner = (f: ArrayLike<number>, [nx, ny]: Vec3, i: number, j: number, k: number, c: number) =>
  f[i + (c & 1) + nx * (j + ((c >> 1) & 1) + ny * (k + (c >> 2)))];

export function cubeIndex(f: ArrayLike<number>, size: Vec3, i: number, j: number, k: number, iso: number): number {
  let idx = 0;
  for (let b = 0; b < 8; b++) if (corner(f, size, i, j, k, VERT_MAP[b]) >= iso) idx |= 1 << b;
  return idx;
}

export function emitCell(
  f: ArrayLike<number>,
  size: Vec3,
  i: number,
  j: number,
  k: number,
  idx: number,
  iso: number,
  out: number[],
): void {
  for (let t = 0; t < 16; t++) {
    const e = TRI_TABLE[idx * 16 + t];
    if (e < 0) break;
    const a = EDGE_A[e];
    const b = EDGE_B[e];
    const va = corner(f, size, i, j, k, a);
    const s = (iso - va) / (corner(f, size, i, j, k, b) - va);
    out.push(
      i + (a & 1) + s * ((b & 1) - (a & 1)),
      j + ((a >> 1) & 1) + s * (((b >> 1) & 1) - ((a >> 1) & 1)),
      k + (a >> 2) + s * ((b >> 2) - (a >> 2)),
    );
  }
}

export function mcCpu(f: ArrayLike<number>, size: Vec3, iso = 0.5): Float32Array {
  const out: number[] = [];
  const [nx, ny, nz] = size;
  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        const idx = cubeIndex(f, size, i, j, k, iso);
        if (idx !== 0 && idx !== 255) emitCell(f, size, i, j, k, idx, iso, out);
      }
  return Float32Array.from(out);
}

/** Order-independent summary (GPU output order is not deterministic). */
export function fingerprint(soup: Float32Array): { tris: number; volume: number; centroid: Vec3 } {
  const tris = soup.length / 9;
  const c: Vec3 = [0, 0, 0];
  for (let p = 0; p < soup.length; p += 3) for (let a = 0; a < 3; a++) c[a] += soup[p + a] / (3 * tris || 1);
  return { tris, volume: meshVolume(soup, Uint32Array.from({ length: 3 * tris }, (_, n) => n)), centroid: c };
}

/** Index-space soup (offset by ``origin``) -> world Surface with flat outward normals. */
export function soupToSurface(soup: Float32Array, origin: Vec3, m: Affine): Surface {
  const n = soup.length / 3;
  const positions = new Float32Array(soup.length);
  for (let p = 0; p < n; p++) {
    const [i, j, k] = [soup[3 * p] + origin[0], soup[3 * p + 1] + origin[1], soup[3 * p + 2] + origin[2]];
    positions[3 * p] = m[0] * i + m[1] * j + m[2] * k + m[3];
    positions[3 * p + 1] = m[4] * i + m[5] * j + m[6] * k + m[7];
    positions[3 * p + 2] = m[8] * i + m[9] * j + m[10] * k + m[11];
  }
  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const indices = new Uint32Array(n);
  for (let t = 0; t < n; t += 3) indices.set(det < 0 ? [t, t + 2, t + 1] : [t, t + 1, t + 2], t);
  const normals = new Float32Array(soup.length);
  for (let t = 0; t < n; t += 3) {
    const [a, b, c] = [3 * indices[t], 3 * indices[t + 1], 3 * indices[t + 2]];
    const u = [0, 1, 2].map((d) => positions[b + d] - positions[a + d]);
    const v = [0, 1, 2].map((d) => positions[c + d] - positions[a + d]);
    const nn = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const len = Math.hypot(nn[0], nn[1], nn[2]) || 1;
    for (const q of [a, b, c]) for (let d = 0; d < 3; d++) normals[q + d] = nn[d] / len;
  }
  return { positions, normals, indices, meshMl: meshVolume(positions, indices) / 1000 };
}

/** Like ``soupToSurface`` but welds shared vertices and gives area-weighted smooth normals (as the vtk.js path). */
export function soupToSmoothSurface(soup: Float32Array, origin: Vec3, m: Affine): Surface {
  const ids = new Map<string, number>();
  const pts: number[] = [];
  const corner = new Uint32Array(soup.length / 3);
  for (let p = 0; p < corner.length; p++) {
    const [i, j, k] = [soup[3 * p], soup[3 * p + 1], soup[3 * p + 2]];
    const key = `${Math.round(i * 1e4)},${Math.round(j * 1e4)},${Math.round(k * 1e4)}`;
    let id = ids.get(key);
    if (id === undefined) {
      id = pts.length / 3;
      ids.set(key, id);
      const [x, y, z] = [i + origin[0], j + origin[1], k + origin[2]];
      pts.push(m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]);
    }
    corner[p] = id;
  }
  const positions = Float32Array.from(pts);
  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const indices = new Uint32Array(corner.length);
  for (let t = 0; t < corner.length; t += 3)
    indices.set(det < 0 ? [corner[t], corner[t + 2], corner[t + 1]] : [corner[t], corner[t + 1], corner[t + 2]], t);
  const normals = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [3 * indices[t], 3 * indices[t + 1], 3 * indices[t + 2]];
    const u = [0, 1, 2].map((d) => positions[b + d] - positions[a + d]);
    const v = [0, 1, 2].map((d) => positions[c + d] - positions[a + d]);
    const nn = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const q of [a, b, c]) for (let d = 0; d < 3; d++) normals[q + d] += nn[d];
  }
  for (let q = 0; q < normals.length; q += 3) {
    const len = Math.hypot(normals[q], normals[q + 1], normals[q + 2]) || 1;
    for (let d = 0; d < 3; d++) normals[q + d] /= len;
  }
  return { positions, normals, indices, meshMl: meshVolume(positions, indices) / 1000 };
}
