import { describe, expect, it } from "vitest";
import { readHeader, readImage } from "nifti-reader-js";
import { annotationNifti } from "./download";

describe("annotation NIfTI export", () => {
  it("preserves oblique, anisotropic LPS geometry in RAS and x-fastest voxel order", () => {
    const mask = [0, 2, 0, 1, 0, 0, 7, 0];
    const buffer = annotationNifti(mask, [2, 2, 2], [1.2, -2.4, 0, 12, 1.6, 1.8, 0, -8, 0, 0, 4, 100, 0, 0, 0, 1]);
    const header = readHeader(buffer)!;
    expect(header.dims.slice(1, 4)).toEqual([2, 2, 2]);
    expect(header.pixDims.slice(1, 4)).toEqual([2, 3, 4]);
    expect(header.sform_code).toBe(1);
    const expected = [[-1.2, 2.4, 0, -12], [-1.6, -1.8, 0, 8], [0, 0, 4, 100], [0, 0, 0, 1]];
    expected.forEach((row, i) => row.forEach((value, j) => expect(header.affine[i][j]).toBeCloseTo(value, 6)));
    expect(Array.from(new Uint8Array(readImage(header, buffer)))).toEqual([0, 1, 0, 1, 0, 0, 1, 0]);
    expect(header.xyzt_units).toBe(2);
  });

  it("refuses dimensions that would truncate or misinterpret voxel data", () => {
    const affine = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    expect(() => annotationNifti([1], [2, 2, 2], affine)).toThrow("dimensions");
    expect(() => annotationNifti([], [0, 2, 2], affine)).toThrow("dimensions");
  });
});
