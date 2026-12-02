import { isNIFTI, readHeader } from "nifti-reader-js";
import type { Vec3 } from "./surface";

export type LocalInfo = {
  name: string;
  bytes: number;
  dims: Vec3;
  /** Voxel size (mm) from pixdim. */
  spacing: Vec3;
  /** Direction each voxel axis points to in RAS, e.g. "RAS", "LPS" (nibabel `aff2axcodes`). */
  axcodes: string;
  /** Which header transform places the voxels in the world; "none" = no orientation in the file. */
  geometry: "sform" | "qform" | "none";
  datatype: number;
};

// uint8, int16, int32, float32, float64, int8, uint16, uint32
const SUPPORTED = new Set([2, 4, 8, 16, 64, 256, 512, 768]);

export async function gunzipIfNeeded(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

export function axcodes(affine: number[][]): string {
  const pos = ["R", "A", "S"];
  const neg = ["L", "P", "I"];
  return [0, 1, 2]
    .map((j) => {
      const col = [0, 1, 2].map((i) => affine[i][j]);
      const i = col.reduce((best, v, k) => (Math.abs(v) > Math.abs(col[best]) ? k : best), 0);
      return col[i] >= 0 ? pos[i] : neg[i];
    })
    .join("");
}

/** Check that an (uncompressed) buffer is a single 3D NIfTI volume the viewer can show. */
export function inspectNifti(buf: ArrayBuffer, name: string): LocalInfo {
  if (!isNIFTI(buf)) throw new Error(`${name}: not a NIfTI-1/2 file (.nii or .nii.gz)`);
  const h = readHeader(buf)!;
  const nd = h.dims[0];
  const extra = h.dims.slice(4, nd + 1).filter((d) => d > 1);
  if (nd < 3 || extra.length) throw new Error(`${name}: only 3D volumes are supported (dims ${h.dims.slice(1, nd + 1).join("×")})`);
  if (!SUPPORTED.has(h.datatypeCode)) throw new Error(`${name}: unsupported NIfTI datatype ${h.datatypeCode}`);
  const dims = [h.dims[1], h.dims[2], h.dims[3]] as Vec3;
  const need = h.vox_offset + (dims[0] * dims[1] * dims[2] * h.numBitsPerVoxel) / 8;
  if (buf.byteLength < need) throw new Error(`${name}: truncated (${buf.byteLength} of ${need} bytes)`);
  return {
    name,
    bytes: buf.byteLength,
    dims,
    spacing: [1, 2, 3].map((i) => Math.abs(h.pixDims[i])) as Vec3,
    axcodes: axcodes(h.affine),
    geometry: h.sform_code > 0 ? "sform" : h.qform_code > 0 ? "qform" : "none",
    datatype: h.datatypeCode,
  };
}

/**
 * Guess CT vs MR from intensities (the header has no modality): CT has air near -1000 HU.
 * MR gets a 1st-99th percentile display window, as the registry cases do.
 */
export function guessModality(data: ArrayLike<number>): { modality: "CT" | "MRI"; window: [number, number] | null } {
  const step = Math.max(1, Math.floor(data.length / 200_000));
  const s: number[] = [];
  for (let i = 0; i < data.length; i += step) s.push(data[i]);
  s.sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  if (q(0.01) <= -500 && q(0.99) < 4000) return { modality: "CT", window: null };
  return { modality: "MRI", window: [q(0.01), q(0.99)] };
}

export function axcodesNote(i: LocalInfo): string {
  return i.geometry === "none" ? "no orientation in header (voxel grid × pixdim)" : `${i.axcodes} (${i.geometry})`;
}
