import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Icon } from "./icons";
import type { Types } from "@cornerstonejs/core";
import { maskStats, toBinaryMask } from "./annot";
import { downloadAnnotation } from "./download";
import { axcodesNote, guessModality, gunzipIfNeeded, inspectNifti, type LocalInfo } from "./local";
import { STATIC, getCase, hexToRgb, listCases, loadMeshes, saveAnnotation, type AnnotationRecord, type CaseDetail, type Label, type Modality } from "./api";
import { PRESETS, SliceViewer, VIEWS, type ErrorStats, type Mode, type Preset, type ViewId } from "./slices";
import { EvalPanel } from "./EvalPanel";
import { CryoOverlay, planeZ, stepCryo } from "./Cryo";
import { liveSurface, meshPref, type MeshEngine } from "./livemesh";
import { pairedCase } from "./pairing";
import { surfaceFromMask, type Surface } from "./surface";
import { OrganView } from "./view3d";
import { CT_RANGE, CT_TF, GpuVolume, buildLut, mrTf, quantize, spacingOf } from "./volren";

type Status = "loading" | "ready" | "error";

declare global {
  interface Window {
    __ap?: Record<string, unknown>;
  }
}

const PRESET_ICON: Record<Preset, ReactNode> = { abdomen: Icon.halfCircle, bone: Icon.diamond, lung: Icon.dottedCircle };
const pretty = (n: string) => n.replace(/_/g, " ");
const MODEL_TAG: Record<string, string> = { synthetic: "S", "totalsegmentator-fast": "TS", "monai-wholebody": "M", "monai-wholebody-lowres": "M3" };
const tag = (id: string) => MODEL_TAG[id] ?? id.slice(0, 2).toUpperCase();
const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

type Draft = {
  voxels: number;
  ml: number;
  meshMl: number;
  dice: number | null;
  ref: number;
  ms: number;
  engine: MeshEngine | null;
  meshMs: number;
};
const MESH_PREF = meshPref(window.location.search);
// ``?vol=vtk.js`` forces the WebGL2 volume renderer (for comparisons).
const VOL_PREF = new URLSearchParams(window.location.search).get("vol") === "vtk.js" ? "vtk.js" : "auto";
const VOL_BG: [number, number, number] = [0.04, 0.05, 0.07];
type VolInfo = { engine: "wgsl" | "vtk.js"; ms: number };
type VolCtl = { range: [number, number]; lut(l: Uint8Array<ArrayBuffer>): void; highlight(id: number, rgb: [number, number, number]): void; coverage(): Promise<number> };

function fitCanvas(c: HTMLCanvasElement): void {
  const s = Math.min(window.devicePixelRatio || 1, 1);
  const [w, h] = [Math.max(1, Math.round(c.clientWidth * s)), Math.max(1, Math.round(c.clientHeight * s))];
  if (c.width !== w || c.height !== h) [c.width, c.height] = [w, h];
}

/** Fraction of canvas pixels that differ from the background (test hook). */
function coverage(src: HTMLCanvasElement): number {
  const c = document.createElement("canvas");
  c.width = 160;
  c.height = Math.max(1, Math.round((160 * src.height) / Math.max(1, src.width)));
  const x = c.getContext("2d", { willReadFrequently: true })!;
  x.drawImage(src, 0, 0, c.width, c.height);
  const px = x.getImageData(0, 0, c.width, c.height).data;
  const bg = VOL_BG.map((v) => v * 255);
  let n = 0;
  for (let i = 0; i < px.length; i += 4) if (Math.abs(px[i] - bg[0]) + Math.abs(px[i + 1] - bg[1]) + Math.abs(px[i + 2] - bg[2]) > 24) n++;
  return n / (px.length / 4);
}

const NO_DRAFT: Draft = { voxels: 0, ml: 0, meshMl: 0, dice: null, ref: 0, ms: 0, engine: null, meshMs: 0 };

async function gpuBackend(): Promise<"webgpu" | "webgl2"> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  try {
    return gpu && (await gpu.requestAdapter()) ? "webgpu" : "webgl2";
  } catch {
    return "webgl2";
  }
}

type Quiz = { target: Label; score: number; tries: number; last: "hit" | "miss" | null };


const LOCAL = "local:";
function localDetail(id: string, local: { info: LocalInfo; url: string } | null): CaseDetail {
  if (!local) throw new Error("the local file is no longer open; open it again");
  return {
    id,
    modality: "CT",
    display_window: null,
    disclaimer: "This file is read in your browser and is not uploaded. The viewer is not for diagnosis.",
    labels: [],
    meshes: null,
    attribution: null,
    files: { "ct.nii.gz": local.url, "labels.nii.gz": "", "meshes.bin.gz": "" },
    predictions: [],
  };
}

export default function App() {
  const [cases, setCases] = useState<string[]>([]);
  const [modalityOf, setModalityOf] = useState<Record<string, Modality>>({});
  const [subjectOf, setSubjectOf] = useState<Record<string, string>>({});
  // World point to restore after switching to the same patient's other scan (shared grid).
  const keepWorld = useRef<Types.Point3 | null>(null);
  const lastOf = useRef<Partial<Record<Modality, string>>>({});
  const [caseId, setCaseId] = useState<string>(() => new URLSearchParams(location.search).get("case") ?? "");
  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [local, setLocal] = useState<{ info: LocalInfo; url: string } | null>(null);
  const localRef = useRef(local);
  localRef.current = local;
  const localSeq = useRef(0);
  const [localError, setLocalError] = useState("");
  const [dragging, setDragging] = useState(false);
  const isLocal = caseId.startsWith(LOCAL);
  const [status, setStatus] = useState<Status>("loading");
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(0);
  const [hover, setHover] = useState<Label | null>(null);
  const [preset, setPreset] = useState<Preset>("abdomen");
  const [info, setInfo] = useState(false);
  const [help, setHelp] = useState(false);
  const [loadingStep, setLoadingStep] = useState("Finding available scans…");
  const [actionError, setActionError] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [backend, setBackend] = useState<"webgpu" | "webgl2" | null>(null);
  const els = useRef<Partial<Record<ViewId, HTMLDivElement | null>>>({});
  const box3d = useRef<HTMLDivElement | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const slices = useRef<SliceViewer | null>(null);
  const organs = useRef<OrganView | null>(null);
  const [volOn, setVolOn] = useState(false);
  const [volInfo, setVolInfo] = useState<VolInfo | null>(null);
  const [volGen, setVolGen] = useState(0);
  const volCanvas = useRef<HTMLCanvasElement | null>(null);
  const volCtl = useRef<VolCtl | null>(null);
  const selectRef = useRef<(id: number, jump: boolean) => void>(() => {});
  const [mode, setModeState] = useState<Mode>("navigate");
  const [draft, setDraft] = useState<Draft>(NO_DRAFT);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<AnnotationRecord | null>(null);
  const seeds = useRef<Record<string, Set<number>>>({});
  const interpolated = useRef(false);
  const selectedRef = useRef(0);
  selectedRef.current = selected;
  const recomputeTimer = useRef<number | undefined>(undefined);
  const [layer, setLayerState] = useState("reference");
  const [errorsOn, setErrorsOn] = useState(false);
  const [errStats, setErrStats] = useState<ErrorStats | null>(null);
  const [evalOn, setEvalOn] = useState(false);
  const [cryoOn, setCryoOn] = useState(false);
  const [cryoOpacity, setCryoOpacity] = useState(0.85);
  const [quiz, setQuiz] = useState<Quiz | null>(null);

  const meshSeq = useRef(0);
  const recompute = useCallback(() => {
    const v = slices.current;
    if (!v) return;
    const t0 = performance.now();
    const grid = v.grid();
    const mask = v.draft();
    const ref = selectedRef.current;
    const st = maskStats(mask, grid.voxelMl, v.reference(), ref);
    const seq = ++meshSeq.current;
    const done = (surf: Surface | null, engine: MeshEngine | null, meshMs: number) => {
      if (seq !== meshSeq.current) return;
      organs.current?.setDraft(surf);
      setDraft({ voxels: st.voxels, ml: st.ml, meshMl: surf?.meshMl ?? 0, dice: st.dice, ref, ms: performance.now() - t0, engine, meshMs });
    };
    if (!st.voxels) return done(null, null, 0);
    void liveSurface(mask, grid.dims, grid.affine, MESH_PREF).then((m) => done(m.surf, m.engine, m.ms));
  }, []);
  const scheduleRecompute = useCallback(() => {
    window.clearTimeout(recomputeTimer.current);
    recomputeTimer.current = window.setTimeout(recompute, 200);
  }, [recompute]);

  useEffect(() => {
    void gpuBackend().then(setBackend);
    listCases()
      .then((cs) => {
        setCases(cs.map((c) => c.id));
        setModalityOf(Object.fromEntries(cs.map((c) => [c.id, c.modality ?? "CT"])));
        setSubjectOf(Object.fromEntries(cs.flatMap((c) => (c.subject ? [[c.id, c.subject]] : []))));
        setCaseId((cur) => cur || cs.find((c) => c.meshes)?.id || cs[0]?.id || "");
        if (!cs.length) throw new Error("no processed cases");
      })
      .catch((e: Error) => (setStatus("error"), setError(e.message)));
  }, []);

  const openLocal = useCallback(async (file: File) => {
    try {
      const buf = await gunzipIfNeeded(await file.arrayBuffer());
      const info = inspectNifti(buf, file.name);
      if (localRef.current) URL.revokeObjectURL(localRef.current.url);
      const next = { info, url: URL.createObjectURL(new Blob([buf])) };
      localRef.current = next;
      setLocal(next);
      setLocalError("");
      setCaseId(`${LOCAL}${++localSeq.current}`);
    } catch (e) {
      setLocalError((e as Error).message);
    }
  }, []);
  const openLocalRef = useRef(openLocal);
  openLocalRef.current = openLocal;
  useEffect(() => {
    const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files");
    const over = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragging(true);
    };
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) setDragging(false);
    };
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragging(false);
      const f = e.dataTransfer!.files[0];
      if (f) void openLocalRef.current(f);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, []);

  const present = useMemo(() => detail?.labels.filter((l) => l.status === "present") ?? [], [detail]);
  const byId = useMemo(() => new Map(present.map((l) => [l.id, l])), [present]);

  const select = useCallback(
    (id: number, jump: boolean) => {
      setSelected(id);
      slices.current?.highlight(id);
      organs.current?.select(id);
      const m = detail?.meshes?.meshes.find((x) => x.id === id);
      if (jump && m) slices.current?.jumpTo(m.centroid_lps as Types.Point3);
    },
    [detail],
  );
  selectRef.current = select;

  const nextTarget = useCallback(
    (prev?: number) => {
      const pool = present.filter((l) => l.id !== prev);
      return pool.length ? pool[Math.floor(Math.random() * pool.length)] : null;
    },
    [present],
  );
  const toggleQuiz = useCallback(() => {
    setQuiz((q) => {
      if (q) return null;
      const t = nextTarget();
      return t ? { target: t, score: 0, tries: 0, last: null } : null;
    });
  }, [nextTarget]);
  useEffect(() => {
    if (!selected) return;
    setQuiz((q) => {
      if (!q) return q;
      const hit = selected === q.target.id;
      const t = hit ? (nextTarget(q.target.id) ?? q.target) : q.target;
      return { target: t, score: q.score + (hit ? 1 : 0), tries: q.tries + 1, last: hit ? "hit" : "miss" };
    });
  }, [selected, nextTarget]);
  useEffect(() => setQuiz(null), [caseId]);

  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;
    setStatus("loading");
    setLoadingStep("Loading CT and organ masks…");
    setActionError("");
    setSelected(0);
    setDraft(NO_DRAFT);
    setSaved(null);
    setModeState("navigate");
    setLayerState("reference");
    setErrorsOn(false);
    seeds.current = {};
    interpolated.current = false;
    let unlisten = () => {};
    (async () => {
      const d = caseId.startsWith(LOCAL) ? localDetail(caseId, localRef.current) : await getCase(caseId);
      if (cancelled) return;
      setDetail(d);
      const viewer = await SliceViewer.create(els.current as Record<ViewId, HTMLDivElement>);
      slices.current = viewer;
      viewer.onGrow = setGrowInfo;
      const organView = new OrganView(box3d.current!, (id) => selectRef.current(id, true));
      organs.current = organView;
      const [meshes] = await Promise.all([
        loadMeshes(d),
        viewer.load(
          d.id,
          { ct: d.files["ct.nii.gz"], labels: d.files["labels.nii.gz"] || null },
          d.labels,
          () => { if (!cancelled) setLoadingStep("Preparing views and 3D surfaces…"); },
          (d.predictions ?? []).map(({ id, file }) => ({ id, file })),
          d.display_window ?? null,
        ),
      ]);
      if (cancelled) return;
      if (caseId.startsWith(LOCAL)) {
        const g = guessModality(viewer.image());
        viewer.setDisplayWindow(g.window);
        setModalityOf((m) => ({ ...m, [caseId]: g.modality }));
        setDetail({ ...d, modality: g.modality, display_window: g.window });
      }
      organView.setMeshes(meshes);
      viewer.listen(() => {});
      unlisten = viewer.onDraftChange(scheduleRecompute);
      if (keepWorld.current) viewer.jumpTo(keepWorld.current);
      keepWorld.current = null;
      setStatus("ready");
    })().catch((e: Error) => {
      console.error(e);
      if (!cancelled) (setStatus("error"), setError(e.message));
    });
    return () => {
      cancelled = true;
      unlisten();
      window.clearTimeout(recomputeTimer.current);
      slices.current?.destroy();
      organs.current?.destroy();
      slices.current = organs.current = null;
    };
  }, [caseId, scheduleRecompute]);

  useEffect(() => {
    if (status === "ready") scheduleRecompute();
  }, [selected, status, scheduleRecompute]);

  const layers = useMemo(() => ["reference", ...(detail?.predictions ?? []).map((p) => p.id)], [detail]);
  const pred = detail?.predictions?.find((p) => p.id === layer) ?? null;
  const rowById = useMemo(() => new Map((pred?.agreement.structures ?? []).map((r) => [r.id, r])), [pred]);

  useEffect(() => {
    const v = slices.current;
    if (status !== "ready" || !v) return;
    v.setLayer(layer);
    const model = layer === "reference" ? null : layer;
    setErrStats(v.errorMap(errorsOn ? model : null, selected));
    const data = model && selected ? v.prediction(model) : null;
    if (data) {
      const g = v.grid();
      const mask = new Uint8Array(data.length);
      for (let i = 0; i < data.length; i++) mask[i] = data[i] === selected ? 1 : 0;
      organs.current?.setPrediction(surfaceFromMask(mask, g.dims, g.affine));
    } else organs.current?.setPrediction(null);
  }, [layer, errorsOn, selected, status]);

  const layersRef = useRef(layers);
  layersRef.current = layers;

  const [growInfo, setGrowInfo] = useState<{ voxels: number; lo: number; hi: number; capped: boolean } | null>(null);
  const setMode = useCallback((m: Mode) => {
    slices.current?.setMode(m);
    setModeState(m);
    if (m !== "grow") setGrowInfo(null);
  }, []);

  const runInterpolate = useCallback(async () => {
    const v = slices.current;
    if (!v || busy) return;
    setBusy(true);
    try {
      await v.interpolate();
      interpolated.current = true;
    } catch (e) {
      setActionError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [busy]);

  const save = useCallback(async () => {
    const v = slices.current;
    if (!v || !detail) return null;
    const grid = v.grid();
    const rec = await saveAnnotation(detail.id, toBinaryMask(v.draft()), {
      geometry: grid.geometry,
      reference_label: selectedRef.current,
      seed_slices: Object.fromEntries(Object.entries(seeds.current).map(([k, s]) => [k, [...s].sort((a, b) => a - b)])),
      interpolated: interpolated.current,
      client: { voxels: draft.voxels, dice: draft.dice, mesh_ml: draft.meshMl, brush_mm: v.brushSize() },
    });
    setSaved(rec);
    return rec;
  }, [detail, draft]);

  const download = async () => {
    const v = slices.current;
    if (!v || downloading) return;
    setDownloading(true);
    setActionError("");
    try {
      const { dims, affine } = v.grid();
      await downloadAnnotation(Uint8Array.from(v.draft()), dims, affine, caseId);
    } catch (e) {
      setActionError((e as Error).message);
    } finally {
      setDownloading(false);
    }
  };

  const down = useRef<[number, number] | null>(null);
  const onSliceUp = useCallback((view: ViewId, e: React.PointerEvent) => {
    const start = down.current;
    down.current = null;
    const v = slices.current;
    if (v && e.button === 0 && v.currentMode !== "navigate") {
      (seeds.current[view] ??= new Set()).add(v.sliceIndex(view));
      setSaved(null);
      return;
    }
    if (!v || e.button !== 0 || !start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 3) return;
    const world = v.worldAt(view, e.clientX, e.clientY);
    v.jumpTo(world);
    selectRef.current(v.labelAt(world), false);
  }, []);

  const modality: Modality = (caseId && modalityOf[caseId]) || "CT";
  const modalities = useMemo(() => [...new Set(Object.values(modalityOf))].sort() as Modality[], [modalityOf]);
  useEffect(() => {
    if (caseId) lastOf.current[modality] = caseId;
  }, [caseId, modality]);
  const switchModality = (m: Modality) => {
    if (m === modality) return;
    const index = cases.map((id) => ({ id, modality: modalityOf[id] ?? "CT", subject: subjectOf[id] }));
    const next = pairedCase(index, caseId, m, lastOf.current[m]);
    if (!next) return;
    keepWorld.current = next.samePatient ? (slices.current?.center() ?? null) : null;
    setCaseId(next.id);
  };
  const isMr = modality === "MRI";
  const applyPreset = (p: Preset) => {
    if (isMrRef.current) {
      slices.current?.resetWindow();
      return;
    }
    setPreset(p);
    slices.current?.setPreset(p);
  };
  const isMrRef = useRef(isMr);
  isMrRef.current = isMr;

  const quizRef = useRef(toggleQuiz);
  quizRef.current = toggleQuiz;
  const interpRef = useRef(runInterpolate);
  interpRef.current = runInterpolate;

  const cryoSlices = useMemo(() => detail?.cryo?.slices ?? [], [detail]);
  const jumpCryo = useCallback(
    (dir: -1 | 0 | 1) => {
      const v = slices.current;
      const z = v?.axialZ();
      const t = v && z != null ? stepCryo(cryoSlices, z, dir) : null;
      const c = v?.center();
      if (v && t && c) v.jumpTo([c[0], c[1], planeZ(t)]);
    },
    [cryoSlices],
  );
  const toggleCryo = useCallback(() => {
    if (!cryoSlices.length) return;
    setCryoOn((on) => {
      if (!on) jumpCryo(0);
      return !on;
    });
  }, [cryoSlices, jumpCryo]);
  const cryoRef = useRef(toggleCryo);
  cryoRef.current = toggleCryo;
  useEffect(() => setCryoOn(false), [caseId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "1") applyPreset("abdomen");
      if (e.key === "2") applyPreset("bone");
      if (e.key === "3") applyPreset("lung");
      const v = slices.current;
      if (e.key === "Escape") {
        if (v?.currentMode !== "navigate") setModeStateAndViewer("navigate");
        else selectRef.current(0, false);
      }
      if (e.key === "b") setModeStateAndViewer("brush");
      if (e.key === "e") setModeStateAndViewer("erase");
      if (e.key === "n") setModeStateAndViewer("navigate");
      if (e.key === "g") setModeStateAndViewer("grow");
      if (e.key === "f") void interpRef.current();
      if (e.key === "z" && (e.ctrlKey || e.metaKey)) (e.shiftKey ? v?.redo() : v?.undo());
      if (e.key === "[" || e.key === "]") v?.setBrushSize(Math.max(2, Math.min(80, v.brushSize() + (e.key === "]" ? 2 : -2))));
      if (e.key === "r") organs.current?.resetCamera();
      if (e.key === "l") {
        const ls = layersRef.current;
        setLayerState((cur) => ls[(ls.indexOf(cur) + 1) % ls.length]);
      }
      if (e.key === "x") setErrorsOn((on) => !on);
      if (e.key === "v") setEvalOn((on) => !on);
      if (e.key === "w") setVolOn((on) => !on);
      if (e.key === "c") cryoRef.current();
      if (e.key === "q") quizRef.current();
    };
    const setModeStateAndViewer = (m: Mode) => {
      slices.current?.setMode(m);
      setModeState(m);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    const v = slices.current;
    const o = organs.current;
    if (!volOn || status !== "ready" || !v || !o) return;
    const g = v.grid();
    const dw = detail?.display_window;
    const range: [number, number] = isMr && dw ? [dw[0], dw[0] + (dw[1] - dw[0]) * 1.25] : CT_RANGE;
    const data = quantize(v.image(), range);
    let cancelled = false;
    let stop = () => {};
    (async () => {
      const canvas = volCanvas.current!;
      const gpu = VOL_PREF === "auto" ? await GpuVolume.create(canvas, VOL_BG).catch(() => null) : null;
      if (cancelled) return gpu?.destroy();
      if (gpu) {
        gpu.setVolume({ data, labels: Uint8Array.from(v.reference()), dims: g.dims, affine: g.affine });
        let busy = false;
        let again = false;
        const draw = async () => {
          if (busy) return void (again = true);
          busy = true;
          do {
            again = false;
            fitCanvas(canvas);
            const ms = await gpu.render(o.worldToClip());
            if (!cancelled) setVolInfo({ engine: "wgsl", ms });
          } while (again && !cancelled);
          busy = false;
        };
        volCtl.current = {
          range,
          lut: (l) => (gpu.setLut(l), void draw()),
          highlight: (id, rgb) => (gpu.setHighlight(id, rgb), void draw()),
          coverage: async () => (fitCanvas(canvas), await gpu.render(o.worldToClip()), coverage(canvas)),
        };
        const unCam = o.onCamera(() => void draw());
        const ro = new ResizeObserver(() => void draw());
        ro.observe(canvas);
        stop = () => (unCam(), ro.disconnect(), gpu.destroy());
      } else {
        const { dimensions, spacing, origin, direction } = g.geometry;
        volCtl.current = {
          range,
          lut: (lut) => {
            const t0 = performance.now();
            o.setVolume({ data, dims: dimensions, spacing, origin, direction, lut, unitMm: Math.min(...spacingOf(g.affine)) });
            setVolInfo({ engine: "vtk.js", ms: performance.now() - t0 });
          },
          highlight: () => {},
          coverage: async () => (o.render(), coverage(o.canvas)),
        };
        stop = () => {
          try {
            o.setVolume(null);
          } catch {
            /* 3D view already destroyed by a case switch */
          }
        };
      }
      setVolGen((n) => n + 1);
    })().catch((e: Error) => console.error("volume rendering failed", e));
    return () => {
      cancelled = true;
      stop();
      volCtl.current = null;
      setVolInfo(null);
    };
  }, [volOn, status, caseId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const c = volCtl.current;
    const dw = detail?.display_window;
    if (c) c.lut(buildLut(isMr && dw ? mrTf([dw[0], dw[1]]) : CT_TF[preset], c.range));
  }, [volGen, preset, isMr, detail]);

  useEffect(() => {
    const c = volCtl.current;
    const l = detail?.labels.find((x) => x.id === selected);
    if (c) c.highlight(l ? l.id : 0, l ? (hexToRgb(l.color).map((x) => x / 255) as [number, number, number]) : [0, 0, 0]);
  }, [volGen, selected, detail]);

  useEffect(() => {
    window.__ap = {
      status,
      modality,
      subject: caseId ? (subjectOf[caseId] ?? null) : null,
      caseId,
      selected,
      backend,
      select: (id: number) => selectRef.current(id, true),
      center: () => slices.current?.center(),
      labelAt: (w: Types.Point3) => slices.current?.labelAt(w),
      voi: (v: ViewId) => slices.current?.voi(v),
      jumpTo: (w: Types.Point3) => slices.current?.jumpTo(w),
      clientAt: (v: ViewId, w: Types.Point3) => slices.current?.clientAt(v, w),
      grid: () => slices.current?.grid(),
      local: local?.info ?? null,
      imageSum: () => {
        const img = slices.current?.image();
        let s = 0;
        for (let i = 0; img && i < img.length; i++) s += img[i];
        return s;
      },
      toClient3d: (w: [number, number, number]) => organs.current?.toClient(w),
      growAt: (w: [number, number, number], subtract = false) => slices.current?.growAt(w, subtract) ?? null,
      volOn,
      setVolume: setVolOn,
      volume: volInfo,
      volCoverage: () => volCtl.current?.coverage() ?? null,
      /** NDC of a world point through the matrix the ray marcher inverts (test hook). */
      volNdc: (w: [number, number, number]) => {
        const m = organs.current?.worldToClip();
        if (!m) return null;
        const c = [0, 1, 2, 3].map((r) => m[4 * r] * w[0] + m[4 * r + 1] * w[1] + m[4 * r + 2] * w[2] + m[4 * r + 3]);
        return [c[0] / c[3], c[1] / c[3]];
      },
      meshes: detail?.meshes?.meshes.map(({ id, name, centroid_lps }) => ({ id, name, centroid_lps })),
      mode,
      draft,
      busy,
      saved,
      seeds: () => Object.fromEntries(Object.entries(seeds.current).map(([k, s]) => [k, [...s]])),
      setMode,
      setBrushSize: (mm: number) => slices.current?.setBrushSize(mm),
      sliceIndex: (v: ViewId) => slices.current?.sliceIndex(v),
      interpolate: runInterpolate,
      undo: () => slices.current?.undo(),
      clearDraft: () => slices.current?.clearDraft(),
      save,
      draftTriangles: () => organs.current?.draftTriangles ?? 0,
      meshBoth: async () => {
        const v = slices.current;
        if (!v) return [];
        const g = v.grid();
        const mask = Uint8Array.from(v.draft());
        const runs = await Promise.all((["auto", "vtk.js"] as const).map((p) => liveSurface(mask, g.dims, g.affine, p)));
        return runs.map((m) => ({ engine: m.engine, ml: m.surf?.meshMl ?? 0, tris: (m.surf?.indices.length ?? 0) / 3 }));
      },
      predictionTriangles: () => organs.current?.predictionTriangles ?? 0,
      layers,
      layer,
      setLayer: setLayerState,
      errorsOn,
      setErrors: setErrorsOn,
      errStats,
      /** Non-empty voxel count per slice along each voxel axis (test hook). */
      draftProfile: () => {
        const v = slices.current;
        if (!v) return null;
        const { dims } = v.grid();
        const m = v.draft();
        const prof = dims.map((n) => new Array<number>(n).fill(0));
        for (let p = 0; p < m.length; p++) {
          if (!(m[p] > 0)) continue;
          prof[0][p % dims[0]]++;
          prof[1][Math.floor(p / dims[0]) % dims[1]]++;
          prof[2][Math.floor(p / (dims[0] * dims[1]))]++;
        }
        return prof.map((a) => a.flatMap((c, i) => (c ? [[i, c]] : [])));
      },
    };
  }, [status, modality, subjectOf, caseId, selected, backend, detail, mode, draft, busy, saved, setMode, runInterpolate, save, layers, layer, errorsOn, errStats, volOn, volInfo]);

  const sel = byId.get(selected);
  const shown = hover ?? sel;

  return (
    <div className="app">
      {dragging && (
        <div className="drop" data-testid="drop">
          Drop a .nii / .nii.gz: it is read in this browser, nothing is uploaded
        </div>
      )}
      <div className="grid">
        {VIEWS.map((v) => (
          <div key={v.id} className="cell" style={{ borderColor: v.color }}>
            <div
              className="viewport"
              data-testid={`view-${v.id}`}
              ref={(el) => {
                els.current[v.id] = el;
              }}
              onPointerDown={(e) => (down.current = [e.clientX, e.clientY])}
              onPointerUp={(e) => onSliceUp(v.id, e)}
              onContextMenu={(e) => e.preventDefault()}
            />
            {v.id === "axial" && cryoOn && status === "ready" && (
              <CryoOverlay viewer={slices.current} slices={cryoSlices} opacity={cryoOpacity} />
            )}
            <span className="tag" style={{ color: v.color }} title={v.id}>
              {v.id[0].toUpperCase() + v.id.slice(1)}
            </span>
          </div>
        ))}
        <div className="cell cell3d">
          <div className="viewport" data-testid="view-3d" ref={box3d} />
          <canvas className="viewport volume" data-testid="volume" ref={volCanvas} hidden={!volOn || volInfo?.engine === "vtk.js"} />
          <span className="tag" title="3D">
            3D
            {volInfo && (
              <span data-testid="volume-engine" title="Volume rendering: engine and frame time">
                {` · ${volInfo.engine === "wgsl" ? "WGSL" : "vtk.js"} ${Math.round(volInfo.ms)} ms`}
              </span>
            )}
          </span>
        </div>
      </div>

      <div className="hud top">
        {modalities.length > 1 && (
          <span className="seg" role="group" aria-label="Modality">
            {modalities.map((m) => (
              <button
                key={m}
                className={m === modality ? "on" : ""}
                aria-label={`Modality ${m}`}
                aria-pressed={m === modality}
                title={
                  caseId && subjectOf[caseId]
                    ? `${m}: same patient (${subjectOf[caseId]}), affine pre-aligned on one grid, not deformably registered`
                    : m === "MRI"
                      ? "MRI (AMOS22; different patients from the CT cases, not registered)"
                      : "CT"
                }
                onClick={() => switchModality(m)}
              >
                {m === "MRI" ? "MR" : "CT"}
              </button>
            ))}
          </span>
        )}
        {(isLocal || cases.filter((c) => modalityOf[c] === modality).length > 1) && (
          <select aria-label="Case" value={caseId} onChange={(e) => setCaseId(e.target.value)}>
            {isLocal && local && <option value={caseId}>{local.info.name}</option>}
            {cases
              .filter((c) => modalityOf[c] === modality)
              .map((c) => (
                <option key={c}>{c}</option>
              ))}
          </select>
        )}
        {isMr && (
          <button aria-label="Window auto" title="MR window: 1st-99th signal percentile (1)" onClick={() => applyPreset("abdomen")}>
            {Icon.halfCircle}
          </button>
        )}
        {!isMr && (Object.keys(PRESETS) as Preset[]).map((p, i) => (
          <button
            key={p}
            className={p === preset ? "on" : ""}
            aria-label={`Window ${p}`}
            title={`${p} (${i + 1})`}
            onClick={() => applyPreset(p)}
          >
            {PRESET_ICON[p]}
          </button>
        ))}
        <button aria-label="Open NIfTI" title="Open your own .nii / .nii.gz (or drop it on the page): read in this browser, nothing is uploaded" onClick={() => fileInput.current?.click()}>
          {Icon.open}
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".nii,.nii.gz,.gz"
          data-testid="open-file"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void openLocal(f);
          }}
        />
        {isLocal && local && (
          <span className="badge" data-testid="local-info" title="Local file: parsed in this browser from the header's affine; nothing is uploaded and no reference labels exist">
            {local.info.name} · {local.info.dims.join("×")} · {local.info.spacing.map((s) => +s.toFixed(2)).join("×")} mm · {axcodesNote(local.info)} · local only
          </span>
        )}
        {localError && (
          <span className="badge warn" data-testid="local-error" title="This file was not opened">
            {Icon.warn} {localError}
          </span>
        )}
        {backend && (
          <span className="badge" data-testid="backend" title="Render backend available">
            {backend === "webgpu" ? "WebGPU" : "WebGL2"}
          </span>
        )}
        {layers.length > 1 && (
          <span className="layers" data-testid="layers">
            {layers.map((l) => (
              <button
                key={l}
                className={l === layer ? "on" : ""}
                aria-label={`Layer ${l}`}
                title={l === "reference" ? "Dataset reference masks (l)" : `${detail?.predictions?.find((p) => p.id === l)?.model.title} (l)`}
                onClick={() => setLayerState(l)}
              >
                {l === "reference" ? Icon.target : tag(l)}
              </button>
            ))}
            <button
              className={errorsOn ? "on" : ""}
              aria-label="Error map"
              title="Errors vs reference: red = extra, blue = missed (x)"
              disabled={layer === "reference"}
              onClick={() => setErrorsOn((on) => !on)}
            >
              ±
            </button>
          </span>
        )}
        {!!detail?.evaluations?.length && (
          <button className={evalOn ? "on" : ""} aria-label="Evaluation" title="Dice vs annotated slices (v)" onClick={() => setEvalOn((on) => !on)}>
            ∑
          </button>
        )}
        {!!cryoSlices.length && (
          <span className="layers">
            <button className={cryoOn ? "on" : ""} aria-label="Cryosection" title="Visible Human cryosection photo on the axial view (c)" onClick={toggleCryo}>
              {Icon.snowflake}
            </button>
            {cryoOn && (
              <>
                <button aria-label="Previous cryosection" onClick={() => jumpCryo(-1)}>{Icon.prev}</button>
                <button aria-label="Next cryosection" onClick={() => jumpCryo(1)}>{Icon.next}</button>
                <input aria-label="Cryosection opacity" type="range" min={0} max={1} step={0.05} value={cryoOpacity} onChange={(e) => setCryoOpacity(Number(e.target.value))} />
              </>
            )}
          </span>
        )}
        <button className={volOn ? "on" : ""} aria-label="Volume" title="Volume rendering: WGSL ray marching, vtk.js without WebGPU (w)" onClick={() => setVolOn((on) => !on)}>
          {Icon.volume}
        </button>
        <button className={quiz ? "on" : ""} aria-label="Quiz" title="Find-the-organ quiz (q)" onClick={toggleQuiz}>
          ?
        </button>
        <button aria-label="About" title="About and licences" onClick={() => setInfo(true)}>
          i
        </button>
        <button aria-label="Help" onClick={() => setHelp(true)}>Help</button>
        <button aria-label="Reset 3D view" title="Reset 3D view (r)" onClick={() => organs.current?.resetCamera()}>Reset view</button>
      </div>

      <div className="tools" data-testid="tools">
        <button className={mode === "brush" ? "on" : ""} aria-label="Brush" title="Draw (b) · [ ] size" onClick={() => setMode(mode === "brush" ? "navigate" : "brush")}>
          {Icon.brush}<span className="tool-label">Draw</span>
        </button>
        <button
          className={mode === "grow" ? "on" : ""}
          aria-label="Grow"
          title="One-click region: click a slice to grow a region of similar intensity (shift-click removes) (g)"
          onClick={() => setMode(mode === "grow" ? "navigate" : "grow")}
        >
          {Icon.grow}<span className="tool-label">Grow</span>
        </button>
        <button className={mode === "erase" ? "on" : ""} aria-label="Eraser" title="Erase (e)" onClick={() => setMode(mode === "erase" ? "navigate" : "erase")}>
          {Icon.erase}<span className="tool-label">Erase</span>
        </button>
        <button aria-label="Interpolate" title="Fill slices between drawings (f)" disabled={!draft.voxels || busy} onClick={() => void runInterpolate()}>
          {busy ? <span className="spinner small" /> : Icon.interpolate}<span className="tool-label">Fill slices</span>
        </button>
        <button aria-label="Undo" title="Undo (Ctrl+Z)" onClick={() => slices.current?.undo()}>
          {Icon.undo}<span className="tool-label">Undo</span>
        </button>
        <button aria-label="Clear" title="Clear region" disabled={!draft.voxels} onClick={() => slices.current?.clearDraft()}>
          {Icon.clear}<span className="tool-label">Clear</span>
        </button>
        {!STATIC && !isLocal && (
          <button aria-label="Save" title="Save region (NIfTI)" disabled={!draft.voxels} onClick={() => void save().catch((e: Error) => setActionError(e.message))}>
            {saved ? Icon.check : Icon.save}<span className="tool-label">Save</span>
          </button>
        )}
        <button aria-label="Download annotation" title="Download your region as a NIfTI file; stays on your device" disabled={!draft.voxels || downloading} onClick={() => void download()}>
          {Icon.save}<span className="tool-label">{downloading ? "Preparing…" : "Download"}</span>
        </button>
      </div>

      {actionError && <div className="action-error" role="alert">{actionError}</div>}

      {draft.voxels > 0 && (
        <div className="draft" data-testid="draft">
          <b>{draft.ml.toFixed(1)} mL</b>
          {draft.dice !== null && byId.get(draft.ref) && (
            <span title="Dice vs dataset reference mask (manual for AMOS22; TotalSegmentator output, not ground truth, for the subset)">
              {" "}
              · Dice {draft.dice.toFixed(2)} vs {pretty(byId.get(draft.ref)!.name)}
            </span>
          )}
          {growInfo && mode === "grow" && (
            <span data-testid="grow-info" title="Last one-click region: intensity range grown from the seed">
              {" "}
              · {Icon.grow} {Math.round(growInfo.lo)}…{Math.round(growInfo.hi)}
              {growInfo.capped ? ` · capped at ${slices.current?.growMm ?? 60} mm` : ""}
            </span>
          )}
          {draft.engine && (
            <span className="mesh-engine" data-testid="mesh-engine" title="Live mesh: marching cubes engine and time">
              {" "}
              · {draft.engine === "wgsl" ? "WGSL" : "vtk.js"} {Math.round(draft.meshMs)} ms
            </span>
          )}
        </div>
      )}

      <div className="organs" data-testid="organs" onPointerLeave={() => setHover(null)}>
        {present.map((l) => (
          <button
            key={l.id}
            className={`dot ${l.id === selected ? "on" : ""}`}
            style={{ background: l.color, opacity: pred ? 0.25 + 0.75 * (rowById.get(l.id)?.dice ?? 0) : 1 }}
            data-dice={rowById.get(l.id)?.dice}
            aria-label={pretty(l.name)}
            onPointerEnter={() => setHover(l)}
            onClick={() => select(l.id === selected ? 0 : l.id, l.id !== selected)}
          />
        ))}
        {shown && (
          <span className="readout" data-testid="readout">
            {pretty(shown.name)} · {shown.volume_ml.toFixed(1)} mL
          </span>
        )}
      </div>

      {pred && sel && (
        <div className="agreement" data-testid="agreement" title={pred.agreement.note}>
          <b>{tag(pred.id)}</b>
          {(() => {
            const r = rowById.get(sel.id);
            if (!r) return <span> · not in reference or prediction</span>;
            return (
              <span>
                {" "}
                · Dice {r.dice.toFixed(2)}
                {r.hd95_mm !== null && ` · HD95 ${r.hd95_mm.toFixed(1)} mm`} · {signed(r.volume_diff_ml)} mL
                {r.status === "missed" && " · missed"}
              </span>
            );
          })()}
          {errStats && (
            <span className="legend">
              <i className="fp" /> {errStats.fp} <i className="fn" /> {errStats.fn}
            </span>
          )}
        </div>
      )}

      {evalOn && sel && detail?.evaluations?.length ? <EvalPanel run={detail.evaluations[detail.evaluations.length - 1]} organ={sel.name} /> : null}

      <h1 className="project-name">Anatomy Portal</h1>
      {status === "ready" && detail?.attribution && !detail.attribution.credit && (
        <div className="case-source">{modality} · {caseId} · <a href={detail.attribution.source_url} target="_blank" rel="noreferrer">Source</a></div>
      )}
      {detail?.attribution?.credit && (
        <div className="credit" data-testid="credit">
          {detail.attribution.credit}
        </div>
      )}

      {quiz && (
        <div className={`quiz ${quiz.last ?? ""}`} data-testid="quiz" data-target={quiz.target.id}>
          Find: <b>{pretty(quiz.target.name)}</b> · {quiz.score}/{quiz.tries}
          {quiz.last === "hit" ? " ✓" : quiz.last === "miss" ? " ✗" : ""}
        </div>
      )}

      {status !== "ready" && (
        <div className={`veil ${status}`} data-testid="status">
          {status === "loading" ? (
            <div className="loading-copy" role="status"><div className="spinner" /><p>{loadingStep}</p></div>
          ) : (
            <div className="loading-copy" role="alert"><p>{error}</p><button onClick={() => window.location.reload()}>Try again</button><button onClick={() => fileInput.current?.click()}>Open a NIfTI file</button></div>
          )}
        </div>
      )}

      {help && (
        <div className="dialog reading-dialog" role="dialog" aria-modal="true" aria-label="Viewer help" onClick={() => setHelp(false)} onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setHelp(false); } }}>
          <div onClick={(e) => e.stopPropagation()}>
            <h2>Using the viewer</h2>
            <p>The three slice views show the scan from different directions. Select an organ in 3D or use the coloured markers to centre the slices on it.</p>
            <p>Scroll within a slice to move through the scan. Hold the right mouse button and drag to adjust contrast, or use the middle button to zoom. Drag within the 3D view to rotate the surfaces. Reset view restores the camera position.</p>
            <p>Draw marks a region on the current slice. After drawing on two or more slices, use Fill slices to estimate the mask between them. The drawings are stored separately from the reference masks.</p>
            <p>Download saves your mask as a <code>.nii.gz</code> file. It keeps the scan&apos;s spatial coordinates, so you can open it alongside the original image in other NIfTI viewers.</p>
            <p>{STATIC || isLocal
              ? "Download your mask before closing the tab. Drawings are not shared with other visitors."
              : "Save writes the mask to the case's annotations folder on the server."}</p>
            <details className="shortcuts">
              <summary>Keyboard controls</summary>
              <dl>
                <dt><kbd>b</kbd> / <kbd>e</kbd></dt><dd>Draw / erase</dd>
                <dt><kbd>g</kbd></dt><dd>Grow a region from a click</dd>
                <dt><kbd>[</kbd> / <kbd>]</kbd></dt><dd>Decrease / increase brush size</dd>
                <dt><kbd>f</kbd></dt><dd>Fill between drawn slices</dd>
                <dt><kbd>Ctrl</kbd> + <kbd>Z</kbd></dt><dd>Undo the last edit</dd>
                <dt><kbd>Esc</kbd></dt><dd>Return to navigation</dd>
                <dt><kbd>r</kbd></dt><dd>Reset the 3D camera</dd>
              </dl>
            </details>
            <button autoFocus aria-label="Close help" onClick={() => setHelp(false)}>Close</button>
          </div>
        </div>
      )}

      {info && (
        <div className="dialog reading-dialog" role="dialog" aria-modal="true" aria-label="About" onClick={() => setInfo(false)} onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setInfo(false); } }}>
          <div onClick={(e) => e.stopPropagation()}>
            <h2>About the viewer</h2>
            <p>The 3D surfaces are reconstructed from the case&apos;s organ masks and use the same coordinates as the scan.</p>
            {detail?.attribution ? (
              <p>
                Case {detail.attribution.case} from{" "}
                <a href={detail.attribution.source_url} target="_blank" rel="noreferrer">
                  {detail.attribution.title ?? detail.attribution.dataset}
                </a>{" "}
                (
                <a href={detail.attribution.licence_url} target="_blank" rel="noreferrer">
                  {detail.attribution.licence}
                </a>
                ).
              </p>
            ) : isLocal ? (
              <p>This file is read in your browser. Its image data and the regions you draw stay on your device.</p>
            ) : (
              <p>Synthetic phantom (no patient data).</p>
            )}
            {detail?.attribution && (
              <>
                <p>{["totalsegmentator_small_v201", "visible_human_male"].includes(detail.attribution.dataset)
                  ? "The reference masks were generated with TotalSegmentator. Comparisons against them measure agreement with model output."
                  : "The origin of the reference labels is documented with the source dataset."}</p>
                <p>The images have been reoriented and resampled for this viewer and may differ from the source&apos;s current release. The data providers do not endorse this project.</p>
                <p className="citation">{detail.attribution.citation}{detail.attribution.credit && <> {detail.attribution.credit}.</>}</p>
              </>
            )}
            <p className="use-note">This viewer is not intended for clinical diagnosis.</p>
            <button autoFocus aria-label="Close project information" onClick={() => setInfo(false)}>Close</button>
          </div>
        </div>
      )}
    </div>
  );
}
