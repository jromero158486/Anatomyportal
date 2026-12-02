import { describe, expect, it } from "vitest";
import { CT_RANGE, CT_TF, buildLut, invert4, mrTf, quantize, spacingOf } from "./volren";

describe("volume rendering helpers", () => {
  it("inverts a row-major affine", () => {
    const a = [0, -2, 0, 10, 1.5, 0, 0, -4, 0, 0, 3, 7, 0, 0, 0, 1];
    const inv = invert4(a)!;
    const mul = (m: number[], v: number[]) => [0, 1, 2, 3].map((r) => m.slice(4 * r, 4 * r + 4).reduce((s, x, c) => s + x * v[c], 0));
    const p = [3, 5, 2, 1];
    expect(mul(inv, mul(a, p)).map((x) => +x.toFixed(9))).toEqual(p);
    expect(invert4([1, 2, 3, 4, 2, 4, 6, 8, 0, 0, 1, 0, 0, 0, 0, 1])).toBeNull();
    expect(spacingOf(a)).toEqual([1.5, 2, 3]);
  });

  it("builds a LUT that is transparent in air and opaque in bone", () => {
    const lut = buildLut(CT_TF.abdomen, CT_RANGE);
    const at = (hu: number) => lut.slice(4 * Math.round(((hu - CT_RANGE[0]) / (CT_RANGE[1] - CT_RANGE[0])) * 255)).slice(0, 4);
    expect(at(-1000)[3]).toBe(0);
    expect(at(40)[3]).toBeGreaterThan(0);
    expect(at(40)[3]).toBeLessThan(at(800)[3]);
    expect(buildLut(CT_TF.bone, CT_RANGE)[4 * 85 + 3]).toBe(0); // 0 HU: soft tissue hidden in the bone preset
  });

  it("quantises into 8 bits and clamps", () => {
    expect([...quantize([-2000, -1000, 500, 2000, 9999], CT_RANGE)]).toEqual([0, 0, 128, 255, 255]);
  });

  it("MR ramp follows the display window", () => {
    const lut = buildLut(mrTf([100, 900]), [0, 1200]);
    expect(lut[3]).toBe(0);
    expect(lut[4 * 255 + 3]).toBeGreaterThan(100);
  });
});
