import type { Affine, Vec3 } from "./surface";

/** NIfTI-1, uint8, x-fastest data; the input affine maps voxels to LPS millimetres. */
export function annotationNifti(mask: ArrayLike<number>, dims: Vec3, affine: Affine): ArrayBuffer {
  if (dims.some((n) => !Number.isInteger(n) || n < 1 || n > 32767) ||
      mask.length !== dims[0] * dims[1] * dims[2]) throw new Error("Invalid annotation dimensions");
  if (affine.length !== 16 || affine.some((n) => !Number.isFinite(n))) throw new Error("Invalid annotation affine");
  const buffer = new ArrayBuffer(352 + mask.length);
  const header = new DataView(buffer);
  header.setInt32(0, 348, true);
  header.setInt16(40, 3, true);
  dims.forEach((n, i) => header.setInt16(42 + i * 2, n, true));
  header.setInt16(68, 1002, true);
  header.setInt16(70, 2, true);
  header.setInt16(72, 8, true);
  header.setFloat32(76, 1, true);
  for (let col = 0; col < 3; col++) {
    header.setFloat32(80 + col * 4, Math.hypot(affine[col], affine[4 + col], affine[8 + col]), true);
  }
  header.setFloat32(108, 352, true);
  header.setFloat32(112, 1, true);
  header.setUint8(123, 2);
  header.setInt16(254, 1, true);
  for (let row = 0; row < 3; row++) {
    const sign = row < 2 ? -1 : 1;
    for (let col = 0; col < 4; col++) header.setFloat32(280 + row * 16 + col * 4, sign * affine[row * 4 + col], true);
  }
  new Uint8Array(buffer, 148, 25).set(new TextEncoder().encode("Anatomy Portal annotation"));
  new Uint8Array(buffer, 344, 4).set([110, 43, 49, 0]);
  const data = new Uint8Array(buffer, 352);
  for (let i = 0; i < mask.length; i++) data[i] = mask[i] > 0 ? 1 : 0;
  return buffer;
}

export async function downloadAnnotation(mask: ArrayLike<number>, dims: Vec3, affine: Affine, caseId: string): Promise<void> {
  const source = new Blob([annotationNifti(mask, dims, affine)]);
  const blob = await new Response(source.stream().pipeThrough(new CompressionStream("gzip"))).blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${caseId.replace(/[^a-zA-Z0-9_.-]/g, "_")}-region.nii.gz`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
