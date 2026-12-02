import { describe, expect, it } from "vitest";
import { surfaceFromMask, type Vec3 } from "./surface";

function sphere(n: number, r: number, c: Vec3): Uint8Array {
  const m = new Uint8Array(n * n * n);
  for (let k = 0; k < n; k++)
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) if ((i - c[0]) ** 2 + (j - c[1]) ** 2 + (k - c[2]) ** 2 <= r * r) m[i + n * (j + n * k)] = 1;
  return m;
}

describe("surfaceFromMask", () => {
  const n = 40;
  const s = 1.5;
  // LPS-like mirrored grid: i runs -x, j runs -y (as for a RAS-stored NIfTI shown in LPS).
  const affine = [-s, 0, 0, 30, 0, -s, 0, 20, 0, 0, s, -10, 0, 0, 0, 1];
  const mask = sphere(n, 10, [20, 18, 21]);
  const voxels = mask.reduce((a, v) => a + v, 0);
  const surf = surfaceFromMask(mask, [n, n, n], affine)!;

  it("encloses about the voxel volume in world units", () => {
    expect(surf.meshMl).toBeGreaterThan(0);
    expect(Math.abs(surf.meshMl - (voxels * s ** 3) / 1000) / ((voxels * s ** 3) / 1000)).toBeLessThan(0.06);
  });

  it("sits at the world position of the voxels", () => {
    const c = [0, 0, 0];
    const np = surf.positions.length / 3;
    for (let p = 0; p < np; p++) for (let a = 0; a < 3; a++) c[a] += surf.positions[3 * p + a] / np;
    expect(c[0]).toBeCloseTo(30 - 20 * s, 0);
    expect(c[1]).toBeCloseTo(20 - 18 * s, 0);
    expect(c[2]).toBeCloseTo(-10 + 21 * s, 0);
  });

  it("has valid indices and outward unit normals", () => {
    const np = surf.positions.length / 3;
    expect(Math.max(...surf.indices)).toBeLessThan(np);
    const centre = [30 - 20 * s, 20 - 18 * s, -10 + 21 * s];
    let outward = 0;
    for (let p = 0; p < np; p++) {
      const nrm = [0, 1, 2].map((a) => surf.normals[3 * p + a]);
      expect(Math.hypot(...nrm)).toBeCloseTo(1, 3);
      const d = [0, 1, 2].map((a) => surf.positions[3 * p + a] - centre[a]);
      if (d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2] > 0) outward++;
    }
    expect(outward / np).toBeGreaterThan(0.95);
  });

  it("closes masks that touch the volume border and returns null when empty", () => {
    const edge = sphere(n, 10, [3, 20, 20]);
    expect(surfaceFromMask(edge, [n, n, n], affine)!.meshMl).toBeGreaterThan(0);
    expect(surfaceFromMask(new Uint8Array(n * n * n), [n, n, n], affine)).toBeNull();
  });
});

it("a single drawn slice still yields a closed slab of one voxel thickness", () => {
  const dims: Vec3 = [20, 20, 10];
  const m = new Uint8Array(20 * 20 * 10);
  for (let j = 5; j < 15; j++) for (let i = 5; i < 15; i++) m[i + 20 * (j + 20 * 4)] = 1;
  const s = surfaceFromMask(m, dims, [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1])!;
  const ml = (100 * 2 * 2 * 4) / 1000;
  expect(Math.abs(s.meshMl - ml) / ml).toBeLessThan(0.25);
});
