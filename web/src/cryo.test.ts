import { describe, expect, it } from "vitest";
import type { CryoSlice } from "./api";
import { cssMatrix, nearestCryo, planeZ, stepCryo } from "./Cryo";

const slice = (name: string, z: number): CryoSlice => ({
  name,
  k: 0,
  z_mm: z,
  corners_lps: [[0, 0, z], [10, 0, z], [0, 10, z]],
  iou: 1,
  file: `${name}.webp`,
});
const ss = [slice("a", -30), slice("b", 0), slice("c", 45)];

describe("cryosection helpers", () => {
  it("shows a photo only within tolerance of its CT plane", () => {
    expect(nearestCryo(ss, 1.2)?.name).toBe("b");
    expect(nearestCryo(ss, 2)).toBeNull();
  });
  it("steps up and down and clamps at the ends", () => {
    expect(stepCryo(ss, 0, 1)?.name).toBe("c");
    expect(stepCryo(ss, 0, -1)?.name).toBe("a");
    expect(stepCryo(ss, 45, 1)?.name).toBe("c");
    expect(stepCryo(ss, 20, 0)?.name).toBe("b");
    expect(planeZ(ss[2])).toBe(45);
  });
  it("maps the image edges onto canvas points", () => {
    expect(cssMatrix([5, 6], [105, 6], [5, 56], 200, 100)).toBe("matrix(0.5, 0, 0, 0.5, 5, 6)");
  });
});
