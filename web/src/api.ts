export type Label = {
  id: number;
  name: string;
  color: string;
  status: "present" | "empty" | "absent";
  voxels: number;
  volume_ml: number;
};

export type MeshEntry = {
  id: number;
  name: string;
  color: string;
  offset: number;
  points: number;
  triangles: number;
  centroid_lps: [number, number, number];
  bbox_lps: [[number, number, number], [number, number, number]];
  voxel_volume_ml: number;
  mesh_volume_ml: number;
};

export type Modality = "CT" | "MRI";

export type CaseDetail = {
  id: string;
  modality?: Modality;
  /** MR only: default [lower, upper] display range (1st-99th signal percentile). */
  display_window?: number[] | null;
  disclaimer: string;
  labels: Label[];
  meshes: { space: "LPS"; meshes: MeshEntry[] } | null;
  attribution: null | {
    dataset: string;
    title?: string;
    licence?: string;
    licence_url?: string;
    source_url?: string;
    citation?: string;
    credit?: string | null;
    case?: string;
  };
  files: Record<"ct.nii.gz" | "labels.nii.gz" | "meshes.bin.gz", string>;
  predictions?: Prediction[];
  evaluations?: Evaluation[];
  cryo?: CryoSet | null;
};

export type CryoSlice = {
  name: string;
  k: number;
  z_mm: number;
  /** World (LPS) edges of the image: top-left, top-right, bottom-left. */
  corners_lps: number[][];
  iou: number;
  file: string;
};

export type CryoSet = { method: string; credit: string | null; note?: string; slices: CryoSlice[] };

export type EvalRow = {
  organ: string;
  method: string;
  k: number | null;
  dice: number;
  hd95_mm: number | null;
  volume_error_pct: number | null;
  runtime_s?: number;
};

export type Evaluation = {
  name: string;
  metric_kind: "accuracy" | "agreement";
  note: string;
  reference_kind: string | null;
  rows: EvalRow[];
};

export type AgreementRow = {
  id: number;
  name: string;
  status: "both" | "missed" | "extra";
  reference_ml: number;
  prediction_ml: number;
  volume_diff_ml: number;
  dice: number;
  hd95_mm: number | null;
  assd_mm: number | null;
  tp_voxels: number;
  fp_voxels: number;
  fn_voxels: number;
};

export type Prediction = {
  id: string;
  file: string;
  runtime_s: number;
  model: { id: string; title: string; licence: string; synthetic: boolean };
  agreement: {
    note: string;
    summary: { structures: number; missed: string[]; extra: string[]; mean_dice: number | null };
    structures: AgreementRow[];
  };
};

export type MeshData = MeshEntry & {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
};

async function json<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

// Static builds read exported JSON files instead of the API.
export const STATIC = import.meta.env.VITE_STATIC === "1";

export const listCases = () =>
  json<{ id: string; modality?: Modality; subject?: string | null; structures: number; meshes: boolean }[]>(STATIC ? "api/cases.json" : "/api/cases");

export const getCase = (id: string) =>
  json<CaseDetail>(STATIC ? `api/cases/${encodeURIComponent(id)}.json` : `/api/cases/${encodeURIComponent(id)}`);

export async function loadMeshes(c: CaseDetail): Promise<MeshData[]> {
  if (!c.meshes) return [];
  const r = await fetch(c.files["meshes.bin.gz"]);
  if (!r.ok || !r.body) throw new Error(`meshes: HTTP ${r.status}`);
  const buf = await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  return c.meshes.meshes.map((m) => {
    const n = m.points * 3;
    return {
      ...m,
      positions: new Float32Array(buf, m.offset, n),
      normals: new Float32Array(buf, m.offset + n * 4, n),
      indices: new Uint32Array(buf, m.offset + n * 8, m.triangles * 3),
    };
  });
}

export function hexToRgb(hex: string): [number, number, number] {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export type AnnotationRecord = {
  id: string;
  case: string;
  voxels: number;
  volume_ml: number;
  interpolated: boolean;
  seed_slices: Record<string, number[]>;
  reference: { id: number; name: string; volume_ml: number; dice: number | null } | null;
  note: string;
};

export async function saveAnnotation(
  caseId: string,
  mask: Uint8Array,
  meta: {
    geometry: { dimensions: number[]; spacing: number[]; origin: number[]; direction: number[] };
    reference_label: number;
    seed_slices: Record<string, number[]>;
    interpolated: boolean;
    client: Record<string, unknown>;
  },
): Promise<AnnotationRecord> {
  if (STATIC) throw new Error("saving is disabled in the static demo");
  const gz = new Blob([mask as BlobPart]).stream().pipeThrough(new CompressionStream("gzip"));
  const body = await new Response(gz).arrayBuffer();
  const r = await fetch(`/api/cases/${encodeURIComponent(caseId)}/annotations`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream", "X-Annotation": JSON.stringify(meta) },
    body,
  });
  if (!r.ok) throw new Error(`save failed: ${r.status} ${(await r.json().catch(() => ({}))).detail ?? ""}`);
  return (await r.json()) as AnnotationRecord;
}
