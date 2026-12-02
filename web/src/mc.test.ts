import { describe, expect, it } from "vitest";
import { cubeIndex, fingerprint, mcCpu, soupToSurface, TRI_TABLE } from "./mc";
import { surfaceFromMask, type Vec3 } from "./surface";

function sphere(n: number, r: number, c: Vec3): Float32Array {
  const m = new Float32Array(n * n * n);
  for (let k = 0; k < n; k++)
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) if ((i - c[0]) ** 2 + (j - c[1]) ** 2 + (k - c[2]) ** 2 <= r * r) m[i + n * (j + n * k)] = 1;
  return m;
}

describe("shared marching cubes", () => {
  const n = 32;
  const mask = sphere(n, 9, [15, 16, 14]);
  const soup = mcCpu(mask, [n, n, n]);
  const s = 1.5;
  const affine = [-s, 0, 0, 30, 0, -s, 0, 20, 0, 0, s, -10, 0, 0, 0, 1];

  it("uses the vtk.js table: empty and full cubes emit nothing", () => {
    expect(TRI_TABLE.length).toBe(4096);
    expect(TRI_TABLE[0]).toBe(-1);
    expect(TRI_TABLE[255 * 16]).toBe(-1);
    expect(cubeIndex(mask, [n, n, n], 15, 16, 14, 0.5)).toBe(255);
  });

  it("gives the same mesh as vtk.js ImageMarchingCubes", () => {
    const ref = surfaceFromMask(mask, [n, n, n], affine)!;
    const surf = soupToSurface(soup, [0, 0, 0], affine);
    expect(surf.indices.length).toBe(ref.indices.length);
    expect(surf.meshMl).toBeCloseTo(ref.meshMl, 4);
  });

  it("is closed and centred on the sphere, with outward normals in world space", () => {
    const f = fingerprint(soup);
    f.centroid.forEach((v, a) => expect(v).toBeCloseTo([15, 16, 14][a], 1));
    const surf = soupToSurface(soup, [0, 0, 0], affine);
    const c = [30 - 15 * s, 20 - 16 * s, -10 + 14 * s];
    let out = 0;
    for (let p = 0; p < surf.positions.length; p += 3)
      out += Number([0, 1, 2].reduce((acc, d) => acc + (surf.positions[p + d] - c[d]) * surf.normals[p + d], 0) > 0);
    expect(out / (surf.positions.length / 3)).toBeGreaterThan(0.95);
  });
});
