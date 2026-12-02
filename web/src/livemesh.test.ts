import { describe, expect, it } from "vitest";
import { mcCpu, soupToSmoothSurface, soupToSurface } from "./mc";
import { cropMask, surfaceFromMask, type Vec3 } from "./surface";

const n = 24;
const dims: Vec3 = [n, n, n];
const affine = [1.5, 0, 0, -10, 0, -1.5, 0, 5, 0, 0, 2, 3, 0, 0, 0, 1];
const mask = new Uint8Array(n ** 3);
for (let k = 0; k < n; k++)
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) if ((i - 11) ** 2 + (j - 12) ** 2 + (k - 10) ** 2 < 49) mask[i + n * (j + n * k)] = 1;

describe("soupToSmoothSurface", () => {
  const c = cropMask(mask, dims)!;
  const soup = mcCpu(c.crop, c.size);
  const smooth = soupToSmoothSurface(soup, c.lo, affine);

  it("welds the soup into a closed mesh with the same volume as vtk.js", () => {
    const flat = soupToSurface(soup, c.lo, affine);
    const ref = surfaceFromMask(mask, dims, affine)!;
    expect(smooth.positions.length).toBeLessThan(flat.positions.length / 4);
    expect(smooth.meshMl).toBeCloseTo(flat.meshMl, 6);
    expect(Math.abs(smooth.meshMl - ref.meshMl) / ref.meshMl).toBeLessThan(1e-3);
    const edges = new Map<string, number>();
    for (let t = 0; t < smooth.indices.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const [a, b] = [smooth.indices[t + e], smooth.indices[t + ((e + 1) % 3)]];
        const key = a < b ? `${a},${b}` : `${b},${a}`;
        edges.set(key, (edges.get(key) ?? 0) + 1);
      }
    expect([...edges.values()].every((v) => v === 2)).toBe(true);
  });

  it("gives unit normals pointing outward", () => {
    const centre = [0, 1, 2].map((d) => smooth.positions.filter((_, q) => q % 3 === d).reduce((s, v) => s + v, 0) / (smooth.positions.length / 3));
    let outward = 0;
    for (let q = 0; q < smooth.normals.length; q += 3) {
      expect(Math.hypot(smooth.normals[q], smooth.normals[q + 1], smooth.normals[q + 2])).toBeCloseTo(1, 5);
      const r = [0, 1, 2].map((d) => smooth.positions[q + d] - centre[d]);
      if (r[0] * smooth.normals[q] + r[1] * smooth.normals[q + 1] + r[2] * smooth.normals[q + 2] > 0) outward++;
    }
    expect(outward / (smooth.normals.length / 3)).toBeGreaterThan(0.99);
  });
});
