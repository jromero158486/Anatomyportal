import { gzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { axcodes, guessModality, gunzipIfNeeded, inspectNifti } from "./local";

function nifti(dims: number[], pixdim: number[], srow: number[][] | null, n = dims.reduce((a, b) => a * b, 1)): ArrayBuffer {
  const buf = new ArrayBuffer(352 + n * 2);
  const v = new DataView(buf);
  v.setInt32(0, 348, true);
  v.setInt16(40, dims.length, true);
  dims.forEach((d, i) => v.setInt16(42 + 2 * i, d, true));
  v.setInt16(70, 4, true); // int16
  v.setInt16(72, 16, true);
  [1, ...pixdim].forEach((p, i) => v.setFloat32(76 + 4 * i, p, true));
  v.setFloat32(108, 352, true);
  if (srow) {
    v.setInt16(254, 1, true);
    srow.forEach((r, i) => r.forEach((x, j) => v.setFloat32(280 + 16 * i + 4 * j, x, true)));
  }
  [0x6e, 0x2b, 0x31, 0].forEach((c, i) => v.setUint8(344 + i, c));
  return buf;
}
const LPS = [
  [-2, 0, 0, 10],
  [0, -1.5, 0, 20],
  [0, 0, 3, -5],
];

describe("local NIfTI", () => {
  it("reads dims, spacing, orientation and which transform the header uses", () => {
    const info = inspectNifti(nifti([4, 5, 6], [2, 1.5, 3], LPS), "a.nii");
    expect(info.dims).toEqual([4, 5, 6]);
    expect(info.spacing).toEqual([2, 1.5, 3]);
    expect(info.axcodes).toBe("LPS");
    expect(info.geometry).toBe("sform");
    expect(inspectNifti(nifti([4, 5, 6], [1, 1, 1], null), "b.nii").geometry).toBe("none");
  });

  it("gunzips .nii.gz and passes plain .nii through", async () => {
    const raw = nifti([3, 3, 3], [1, 1, 1], LPS);
    const gz = gzipSync(new Uint8Array(raw));
    const back = await gunzipIfNeeded(gz.buffer.slice(gz.byteOffset, gz.byteOffset + gz.byteLength) as ArrayBuffer);
    expect(new Uint8Array(back)).toEqual(new Uint8Array(raw));
    expect(await gunzipIfNeeded(raw)).toBe(raw);
  });

  it("rejects non-NIfTI, 4D and truncated files with a reason", () => {
    expect(() => inspectNifti(new ArrayBuffer(400), "x.txt")).toThrow(/not a NIfTI/);
    expect(() => inspectNifti(nifti([4, 4, 4, 3], [1, 1, 1, 1], LPS), "t.nii")).toThrow(/only 3D/);
    expect(() => inspectNifti(nifti([4, 4, 4, 1], [1, 1, 1, 1], LPS), "t1.nii").dims).not.toThrow();
    expect(() => inspectNifti(nifti([8, 8, 8], [1, 1, 1], LPS, 10), "short.nii")).toThrow(/truncated/);
  });

  it("axcodes follows the dominant direction of each column", () => {
    expect(axcodes([[0, 0, 1], [-1, 0, 0], [0, 0.9, 0.2]])).toBe("PSR");
  });

  it("guesses CT from air near -1000 HU and gives MR a percentile window", () => {
    const ct = Array.from({ length: 1000 }, (_, i) => (i < 300 ? -1000 : 40));
    expect(guessModality(ct)).toEqual({ modality: "CT", window: null });
    const mr = Array.from({ length: 1000 }, (_, i) => i);
    const g = guessModality(mr);
    expect(g.modality).toBe("MRI");
    expect(g.window![0]).toBeLessThan(20);
    expect(g.window![1]).toBeGreaterThan(980);
  });
});
