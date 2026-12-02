import { describe, expect, it } from "vitest";
import { regionGrow } from "./grow";

const dims: [number, number, number] = [40, 40, 40];
function phantom(noise = 0): Float32Array {
  const img = new Float32Array(40 ** 3);
  let s = 1;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647 - 0.5) * 2 * noise;
  for (let k = 0; k < 40; k++)
    for (let j = 0; j < 40; j++)
      for (let i = 0; i < 40; i++) {
        const inSphere = (i - 20) ** 2 + (j - 20) ** 2 + (k - 20) ** 2 <= 100;
        img[i + 40 * (j + 40 * k)] = (inSphere ? 60 : -100) + rnd();
      }
  return img;
}
const sphereVoxels = Array.from(phantom()).filter((v) => v === 60).length;

describe("regionGrow", () => {
  it("fills a bright sphere from one click inside it and nothing outside", () => {
    const r = regionGrow(phantom(10), dims, [21, 19, 20], { spacing: [1, 1, 1], minTol: 40 });
    expect(r.voxels).toBe(sphereVoxels);
    expect(r.mask[0]).toBe(0);
    expect(r.capped).toBe(false);
    expect(r.lo).toBeLessThan(60);
    expect(r.hi).toBeGreaterThan(60);
  });

  it("stops at the radius cap (in mm, using spacing) instead of leaking", () => {
    const r = regionGrow(phantom(), dims, [2, 2, 2], { spacing: [2, 2, 2], tol: 5, maxMm: 10 });
    expect(r.capped).toBe(true);
    expect(r.voxels).toBeLessThan(4 * Math.PI * 5 ** 3);
    expect(r.voxels).toBeGreaterThan(50);
  });

  it("returns an empty mask for a seed outside the volume", () => {
    expect(regionGrow(phantom(), dims, [-3, 0, 0], { spacing: [1, 1, 1] }).voxels).toBe(0);
  });
});
