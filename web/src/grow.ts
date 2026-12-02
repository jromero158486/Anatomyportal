import type { Vec3 } from "./surface";

export type GrowOptions = {
  /** Voxel spacing (mm), x fastest. */
  spacing: Vec3;
  /** Intensity half-width around the seed mean; default `max(minTol, k · seed std)`. */
  tol?: number;
  k?: number;
  minTol?: number;
  /** Growth never leaves a ball of this radius (mm) around the seed. */
  maxMm?: number;
};
export type GrowResult = { mask: Uint8Array; voxels: number; lo: number; hi: number; capped: boolean };

/**
 * One-click segmentation: 6-connected flood fill from `seed` over voxels whose intensity is
 * within `tol` of the mean of the seed's 3×3×3 neighbourhood, confined to a ball of `maxMm`.
 */
export function regionGrow(img: ArrayLike<number>, dims: Vec3, seed: Vec3, o: GrowOptions): GrowResult {
  const [nx, ny, nz] = dims;
  const [sx, sy, sz] = o.spacing;
  const [ci, cj, ck] = seed.map(Math.round);
  const mask = new Uint8Array(nx * ny * nz);
  const inside = (i: number, j: number, k: number) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz;
  if (!inside(ci, cj, ck)) return { mask, voxels: 0, lo: 0, hi: 0, capped: false };
  let sum = 0;
  let sq = 0;
  let n = 0;
  for (let dk = -1; dk <= 1; dk++)
    for (let dj = -1; dj <= 1; dj++)
      for (let di = -1; di <= 1; di++)
        if (inside(ci + di, cj + dj, ck + dk)) {
          const v = img[ci + di + nx * (cj + dj + ny * (ck + dk))];
          sum += v;
          sq += v * v;
          n++;
        }
  const mean = sum / n;
  const std = Math.sqrt(Math.max(0, sq / n - mean * mean));
  const tol = o.tol ?? Math.max(o.minTol ?? 0, (o.k ?? 2.5) * std);
  const [lo, hi] = [mean - tol, mean + tol];
  const r2 = (o.maxMm ?? 60) ** 2;
  let capped = false;
  const queue = new Int32Array(nx * ny * nz);
  let head = 0;
  let tail = 0;
  const start = ci + nx * (cj + ny * ck);
  mask[start] = 1;
  queue[tail++] = start;
  const nb: Vec3[] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ];
  while (head < tail) {
    const p = queue[head++];
    const i = p % nx;
    const j = Math.floor(p / nx) % ny;
    const k = Math.floor(p / (nx * ny));
    for (const [di, dj, dk] of nb) {
      const [a, b, c] = [i + di, j + dj, k + dk];
      if (!inside(a, b, c)) continue;
      const q = a + nx * (b + ny * c);
      if (mask[q]) continue;
      const v = img[q];
      if (v < lo || v > hi) continue;
      if (((a - ci) * sx) ** 2 + ((b - cj) * sy) ** 2 + ((c - ck) * sz) ** 2 > r2) {
        capped = true;
        continue;
      }
      mask[q] = 1;
      queue[tail++] = q;
    }
  }
  return { mask, voxels: tail, lo, hi, capped };
}
