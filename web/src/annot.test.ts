import { describe, expect, it } from "vitest";
import { maskStats, toBinaryMask } from "./annot";

describe("maskStats", () => {
  const ref = Uint8Array.from([0, 5, 5, 5, 5, 2, 0, 0]);
  it("counts volume and Dice against one reference label", () => {
    const mask = Uint16Array.from([0, 1, 1, 0, 0, 1, 0, 0]);
    const s = maskStats(mask, 3.375e-3, ref, 5);
    expect(s.voxels).toBe(3);
    expect(s.ml).toBeCloseTo(3 * 3.375e-3);
    expect(s.refVoxels).toBe(4);
    expect(s.dice).toBeCloseTo((2 * 2) / 7);
  });
  it("is perfect on identical masks and null without a reference", () => {
    expect(maskStats(ref.map((v) => (v === 5 ? 1 : 0)), 1, ref, 5).dice).toBe(1);
    expect(maskStats(ref, 1).dice).toBeNull();
    expect(maskStats(new Uint8Array(8), 1, ref, 9).dice).toBeNull();
  });
  it("binarises any label value", () => {
    expect(Array.from(toBinaryMask([0, 3, 255, 0]))).toEqual([0, 1, 1, 0]);
  });
});
