import {
  Enums as csEnums,
  RenderingEngine,
  type Types,
  cache,
  eventTarget,
  imageLoader,
  init as csInit,
  metaData,
  setVolumesForViewports,
  utilities as csUtils,
  volumeLoader,
} from "@cornerstonejs/core";
import {
  cornerstoneNiftiImageLoader,
  createNiftiImageIdsAndCacheMetadata,
} from "@cornerstonejs/nifti-volume-loader";
import { interpolate } from "@cornerstonejs/labelmap-interpolation";
import {
  BrushTool,
  CrosshairsTool,
  Enums as toolEnums,
  StackScrollTool,
  ToolGroupManager,
  WindowLevelTool,
  ZoomTool,
  addTool,
  init as toolsInit,
  segmentation,
  utilities as toolUtils,
} from "@cornerstonejs/tools";
import { hexToRgb, type Label } from "./api";
import { regionGrow, type GrowResult } from "./grow";
import type { Vec3 } from "./surface";

export const VIEWS = [
  { id: "axial", orientation: csEnums.OrientationAxis.AXIAL, color: "#ff5f5f" },
  { id: "coronal", orientation: csEnums.OrientationAxis.CORONAL, color: "#5fd35f" },
  { id: "sagittal", orientation: csEnums.OrientationAxis.SAGITTAL, color: "#5f9fff" },
] as const;
export type ViewId = (typeof VIEWS)[number]["id"];

export const PRESETS = {
  abdomen: { window: 400, level: 40 },
  bone: { window: 1800, level: 400 },
  lung: { window: 1500, level: -600 },
} as const;
export type Preset = keyof typeof PRESETS;

const ENGINE = "ap-engine";
const TOOLS = "ap-mpr";
const SEG = "ap-labels";
const DRAFT = "ap-draft";
const DRAFT_COLOR: Types.Color = [255, 214, 10, 210];
const ERR = "ap-errors";
const ERR_LUT: Types.ColorLUT = [
  [0, 0, 0, 0],
  [255, 70, 70, 210], // predicted but not in the reference (false positive)
  [60, 150, 255, 210], // in the reference but not predicted (false negative)
  [210, 210, 210, 70], // agreement
];
const predSeg = (id: string) => `ap-pred-${id}`;
export type ErrorStats = { fp: number; fn: number; tp: number };
export type Mode = "navigate" | "brush" | "erase" | "grow";
export type Grid = {
  dims: [number, number, number];
  /** Row-major 4×4 index→LPS world. */
  affine: number[];
  voxelMl: number;
  geometry: { dimensions: number[]; spacing: number[]; origin: number[]; direction: number[] };
};
type Memo = { restoreMemo(isUndo?: boolean): void };
let initialised: Promise<void> | null = null;

// nifti-volume-loader 5.11 writes pixelSpacing as [x, y], but core reads it in DICOM order
// ([row spacing = y, column spacing = x]), swapping in-plane spacing on anisotropic grids.
let reentrant = false;
function niftiSpacingFix(type: string, imageId: string): unknown {
  if (reentrant || type !== "imagePlaneModule" || !imageId.startsWith("nifti:")) return undefined;
  reentrant = true;
  try {
    const m = metaData.get(type, imageId) as { rowPixelSpacing: number; columnPixelSpacing: number } | undefined;
    return m && { ...m, pixelSpacing: [m.rowPixelSpacing, m.columnPixelSpacing] };
  } finally {
    reentrant = false;
  }
}

function initOnce(): Promise<void> {
  initialised ??= (async () => {
    await csInit();
    toolsInit();
    imageLoader.registerImageLoader("nifti", cornerstoneNiftiImageLoader as never);
    metaData.addProvider(niftiSpacingFix, 100_000);
    for (const T of [CrosshairsTool, WindowLevelTool, StackScrollTool, ZoomTool, BrushTool]) addTool(T);
  })();
  return initialised;
}

export type CenterListener = (world: Types.Point3) => void;

export class SliceViewer {
  readonly engine: RenderingEngine;
  private ctId = "";
  private displayWindow: number[] | null = null;
  private onCenter: CenterListener | null = null;
  private selected = 0;
  private labels: Label[] = [];
  private segVolumeId = "";
  private draftVolumeId = "";
  private mode: Mode = "navigate";
  private predVolumes = new Map<string, string>();
  private errorVolumeId = "";
  private layer = "reference";

  private constructor(engine: RenderingEngine) {
    this.engine = engine;
  }

  static async create(elements: Record<ViewId, HTMLDivElement>): Promise<SliceViewer> {
    await initOnce();
    const engine = new RenderingEngine(ENGINE);
    engine.setViewports(
      VIEWS.map((v) => ({
        viewportId: v.id,
        type: csEnums.ViewportType.ORTHOGRAPHIC,
        element: elements[v.id],
        defaultOptions: { orientation: v.orientation, background: [0, 0, 0] as Types.Point3 },
      })),
    );
    const group = ToolGroupManager.createToolGroup(TOOLS)!;
    VIEWS.forEach((v) => group.addViewport(v.id, ENGINE));
    group.addTool(CrosshairsTool.toolName, {
      getReferenceLineColor: (id: string) => VIEWS.find((v) => v.id === id)?.color ?? "#fff",
      getReferenceLineControllable: () => true,
      getReferenceLineDraggableRotatable: () => false,
      getReferenceLineSlabThicknessControlsOn: () => false,
    });
    group.addTool(WindowLevelTool.toolName);
    group.addTool(StackScrollTool.toolName);
    group.addTool(ZoomTool.toolName);
    group.addTool(BrushTool.toolName, {
      activeStrategy: "FILL_INSIDE_CIRCLE",
      brushSize: 12,
      preview: { enabled: false },
    });
    const { MouseBindings } = toolEnums;
    group.setToolActive(CrosshairsTool.toolName, { bindings: [{ mouseButton: MouseBindings.Primary }] });
    group.setToolActive(WindowLevelTool.toolName, { bindings: [{ mouseButton: MouseBindings.Secondary }] });
    group.setToolActive(ZoomTool.toolName, { bindings: [{ mouseButton: MouseBindings.Auxiliary }] });
    group.setToolActive(StackScrollTool.toolName, { bindings: [{ mouseButton: MouseBindings.Wheel }] });
    return new SliceViewer(engine);
  }

  async load(
    caseId: string,
    files: { ct: string; labels: string | null },
    labels: Label[],
    onProgress?: (fraction: number) => void,
    predictions: { id: string; file: string }[] = [],
    displayWindow: number[] | null = null,
  ): Promise<void> {
    this.labels = labels;
    this.displayWindow = displayWindow;
    // Absolute (/api/...) when served, relative (api/...) in the static demo build.
    const abs = (u: string) => new URL(u, window.location.href).href;
    this.ctId = `nifti:ct-${caseId}`;
    const segVolumeId = `nifti:labels-${caseId}`;
    this.segVolumeId = segVolumeId;
    const [ctIds, lblIds] = await Promise.all([
      createNiftiImageIdsAndCacheMetadata({ url: abs(files.ct) }),
      files.labels ? createNiftiImageIdsAndCacheMetadata({ url: abs(files.labels) }) : null,
    ]);
    const ct = await volumeLoader.createAndCacheVolume(this.ctId, { imageIds: ctIds });
    const lbl = lblIds ? await volumeLoader.createAndCacheVolume(segVolumeId, { imageIds: lblIds }) : null;
    this.predVolumes.clear();
    const preds = await Promise.all(
      predictions.map(async (p) => {
        const volumeId = `nifti:pred-${caseId}-${p.id}`;
        this.predVolumes.set(p.id, volumeId);
        const imageIds = await createNiftiImageIdsAndCacheMetadata({ url: abs(p.file) });
        return volumeLoader.createAndCacheVolume(volumeId, { imageIds });
      }),
    );
    await Promise.all(
      [ct, ...(lbl ? [lbl] : []), ...preds].map((v) => new Promise<void>((res) => (v as unknown as { load(cb: () => void): void }).load(() => res()))),
    );
    if (!lbl) volumeLoader.createAndCacheDerivedLabelmapVolume(this.ctId, { volumeId: segVolumeId });
    onProgress?.(1);
    const ids = VIEWS.map((v) => v.id);
    await setVolumesForViewports(this.engine, [{ volumeId: this.ctId }], ids);
    segmentation.addSegmentations([
      {
        segmentationId: SEG,
        representation: {
          type: toolEnums.SegmentationRepresentations.Labelmap,
          data: { volumeId: segVolumeId },
        },
      },
    ]);
    const lut: Types.ColorLUT = Array.from({ length: 256 }, () => [0, 0, 0, 0]);
    for (const l of labels) lut[l.id] = [...hexToRgb(l.color), 140];
    const lutIndex = segmentation.config.color.addColorLUT(lut);
    // Editable "my region" layer on the CT grid; the reference labelmap is never modified.
    this.draftVolumeId = `ap-draft-${caseId}`;
    volumeLoader.createAndCacheDerivedLabelmapVolume(this.ctId, { volumeId: this.draftVolumeId });
    segmentation.addSegmentations([
      {
        segmentationId: DRAFT,
        representation: {
          type: toolEnums.SegmentationRepresentations.Labelmap,
          data: { volumeId: this.draftVolumeId },
        },
      },
    ]);
    const draftLut: Types.ColorLUT = [
      [0, 0, 0, 0],
      [...DRAFT_COLOR],
    ];
    const draftLutIndex = segmentation.config.color.addColorLUT(draftLut);
    const extra: { segmentationId: string; config: { colorLUTOrIndex: number } }[] = [];
    for (const [model, volumeId] of this.predVolumes) {
      segmentation.addSegmentations([
        {
          segmentationId: predSeg(model),
          representation: { type: toolEnums.SegmentationRepresentations.Labelmap, data: { volumeId } },
        },
      ]);
      extra.push({ segmentationId: predSeg(model), config: { colorLUTOrIndex: lutIndex } });
    }
    if (this.predVolumes.size) {
      this.errorVolumeId = `ap-errors-${caseId}`;
      volumeLoader.createAndCacheDerivedLabelmapVolume(this.ctId, { volumeId: this.errorVolumeId });
      segmentation.addSegmentations([
        {
          segmentationId: ERR,
          representation: {
            type: toolEnums.SegmentationRepresentations.Labelmap,
            data: { volumeId: this.errorVolumeId },
          },
        },
      ]);
      extra.push({ segmentationId: ERR, config: { colorLUTOrIndex: segmentation.config.color.addColorLUT(ERR_LUT) } });
    }
    for (const id of ids) {
      await segmentation.addLabelmapRepresentationToViewport(id, [
        { segmentationId: SEG, config: { colorLUTOrIndex: lutIndex } },
        ...extra,
        { segmentationId: DRAFT, config: { colorLUTOrIndex: draftLutIndex } },
      ]);
      segmentation.activeSegmentation.setActiveSegmentation(id, DRAFT);
    }
    segmentation.segmentIndex.setActiveSegmentIndex(DRAFT, 1);
    // Labelmap actors are attached asynchronously and each attach resets that viewport's camera;
    // report "loaded" only once CT + reference + draft actors are on every view.
    await this.actorsAttached(3 + extra.length);
    this.layer = "reference";
    for (const { segmentationId } of extra) this.setVisible(segmentationId, false);
    segmentation.config.style.setStyle(
      { type: toolEnums.SegmentationRepresentations.Labelmap },
      { renderOutline: true, outlineWidth: 1, fillAlpha: 0.45, outlineOpacity: 0.9 },
    );
    this.resetWindow();
    this.engine.render();
    this.engine.getViewports().forEach((vp) => {
      vp.element.addEventListener(csEnums.Events.CAMERA_MODIFIED, () => this.emitCenter());
      vp.element.addEventListener("click", (e) => {
        if (this.mode !== "grow") return;
        const r = vp.element.getBoundingClientRect();
        this.growAt(vp.canvasToWorld([e.clientX - r.left, e.clientY - r.top]), e.shiftKey);
      });
    });
  }

  private async actorsAttached(n: number, timeoutMs = 30_000): Promise<void> {
    const t0 = performance.now();
    while (this.engine.getViewports().some((vp) => vp.getActors().length < n)) {
      if (performance.now() - t0 > timeoutMs) {
        console.warn(`labelmap actors not attached after ${timeoutMs} ms`);
        return;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
  }

  private setVisible(segmentationId: string, visible: boolean): void {
    for (const v of VIEWS) {
      segmentation.config.visibility.setSegmentationRepresentationVisibility(
        v.id,
        { segmentationId, type: toolEnums.SegmentationRepresentations.Labelmap },
        visible,
      );
    }
  }

  setLayer(layer: string): void {
    if (layer !== "reference" && !this.predVolumes.has(layer)) return;
    this.layer = layer;
    this.setVisible(SEG, layer === "reference");
    for (const model of this.predVolumes.keys()) this.setVisible(predSeg(model), model === layer);
    this.engine.render();
  }

  get currentLayer(): string {
    return this.layer;
  }

  prediction(model: string): ArrayLike<number> | null {
    const id = this.predVolumes.get(model);
    return id ? this.volume(id).voxelManager!.getCompleteScalarDataArray!() : null;
  }

  /** Paint false positives (1), false negatives (2) and agreement (3) of `model` vs the reference; 0 = all organs. */
  errorMap(model: string | null, labelId: number): ErrorStats | null {
    if (!this.errorVolumeId) return null;
    const pred = model ? this.prediction(model) : null;
    const vm = this.volume(this.errorVolumeId).voxelManager!;
    const ref = this.reference();
    const out = new Uint8Array(ref.length);
    const stats: ErrorStats = { fp: 0, fn: 0, tp: 0 };
    if (pred) {
      for (let i = 0; i < ref.length; i++) {
        const r = ref[i];
        const p = pred[i];
        const inR = labelId ? r === labelId : r > 0;
        const inP = labelId ? p === labelId : p > 0;
        if (inP && (!inR || (!labelId && p !== r))) (out[i] = 1), stats.fp++;
        else if (inR && !inP) (out[i] = 2), stats.fn++;
        else if (inR && inP) (out[i] = 3), stats.tp++;
      }
    }
    vm.setCompleteScalarDataArray!(out);
    segmentation.triggerSegmentationEvents.triggerSegmentationDataModified(ERR);
    this.setVisible(ERR, !!pred);
    // The error map replaces the prediction fill so false positives are not hidden under it.
    for (const m of this.predVolumes.keys()) this.setVisible(predSeg(m), m === this.layer && !pred);
    this.engine.render();
    return pred ? stats : null;
  }

  setMode(mode: Mode): void {
    const group = ToolGroupManager.getToolGroup(TOOLS)!;
    const primary = [{ mouseButton: toolEnums.MouseBindings.Primary }];
    this.mode = mode;
    if (mode === "grow") {
      group.setToolPassive(BrushTool.toolName);
      group.setToolPassive(CrosshairsTool.toolName);
    } else if (mode === "navigate") {
      group.setToolPassive(BrushTool.toolName);
      group.setToolActive(CrosshairsTool.toolName, { bindings: primary });
    } else {
      group.setToolPassive(CrosshairsTool.toolName);
      group.setToolConfiguration(BrushTool.toolName, {
        activeStrategy: mode === "brush" ? "FILL_INSIDE_CIRCLE" : "ERASE_INSIDE_CIRCLE",
      });
      group.setToolActive(BrushTool.toolName, { bindings: primary });
    }
    this.engine.render();
  }

  get currentMode(): Mode {
    return this.mode;
  }

  setBrushSize(mm: number): void {
    toolUtils.segmentation.setBrushSizeForToolGroup(TOOLS, mm);
  }

  brushSize(): number {
    return toolUtils.segmentation.getBrushSizeForToolGroup(TOOLS) ?? 0;
  }

  sliceIndex(viewId: ViewId): number {
    return (this.engine.getViewport(viewId) as Types.IVolumeViewport).getSliceIndex();
  }

  private volume(id: string): Types.IImageVolume {
    return cache.getVolume(id)!;
  }

  /** Scan intensities (HU for CT), x fastest. */
  image(): ArrayLike<number> {
    return this.volume(this.ctId).voxelManager!.getCompleteScalarDataArray!();
  }

  draft(): ArrayLike<number> {
    return this.volume(this.draftVolumeId).voxelManager!.getCompleteScalarDataArray!();
  }

  reference(): ArrayLike<number> {
    return this.volume(this.segVolumeId).voxelManager!.getCompleteScalarDataArray!();
  }

  grid(): Grid {
    const v = this.volume(this.draftVolumeId);
    const d = Array.from(v.direction);
    const affine = [0, 1, 2].flatMap((r) => [
      d[r] * v.spacing[0],
      d[3 + r] * v.spacing[1],
      d[6 + r] * v.spacing[2],
      v.origin[r],
    ]);
    return {
      dims: [v.dimensions[0], v.dimensions[1], v.dimensions[2]],
      affine: [...affine, 0, 0, 0, 1],
      voxelMl: (v.spacing[0] * v.spacing[1] * v.spacing[2]) / 1000,
      geometry: {
        dimensions: Array.from(v.dimensions),
        spacing: Array.from(v.spacing),
        origin: Array.from(v.origin),
        direction: d,
      },
    };
  }

  onDraftChange(cb: () => void): () => void {
    const handler = (e: Event) => {
      if ((e as CustomEvent<{ segmentationId: string }>).detail?.segmentationId === DRAFT) cb();
    };
    eventTarget.addEventListener(toolEnums.Events.SEGMENTATION_DATA_MODIFIED, handler);
    return () => eventTarget.removeEventListener(toolEnums.Events.SEGMENTATION_DATA_MODIFIED, handler);
  }

  /** Replace the whole draft and record it as one undoable step. */
  private replaceDraft(next: ArrayLike<number>, before: ArrayLike<number>): void {
    const vm = this.volume(this.draftVolumeId).voxelManager!;
    const prev = Uint8Array.from(before);
    const after = Uint8Array.from(next);
    const apply = (data: Uint8Array) => {
      vm.setCompleteScalarDataArray!(Uint8Array.from(data));
      segmentation.triggerSegmentationEvents.triggerSegmentationDataModified(DRAFT);
    };
    apply(after);
    const memo: Memo = { restoreMemo: (isUndo) => apply(isUndo ? prev : after) };
    csUtils.HistoryMemo.DefaultHistoryMemo.push(memo as never);
  }

  /** ITK morphological contour interpolation runs in a worker. */
  async interpolate(): Promise<void> {
    const before = Uint8Array.from(this.draft());
    await interpolate({ segmentationId: DRAFT, segmentIndex: 1, configuration: { preview: false } });
    const after = Uint8Array.from(this.draft());
    this.replaceDraft(after, before);
  }

  /** Radius cap (mm) for one-click growing. */
  growMm = 60;
  onGrow: ((r: Omit<GrowResult, "mask">) => void) | null = null;

  /**
   * Grow or subtract a region as one undoable step. Tolerance floor: 40 HU on CT,
   * 8 % of the display window on MR.
   */
  growAt(world: Types.Point3, subtract = false): Omit<GrowResult, "mask"> {
    const vol = this.volume(this.ctId);
    const seed = csUtils.transformWorldToIndexContinuous(vol.imageData!, world) as Vec3;
    const dims = [vol.dimensions[0], vol.dimensions[1], vol.dimensions[2]] as Vec3;
    const spacing = [vol.spacing[0], vol.spacing[1], vol.spacing[2]] as Vec3;
    const dw = this.displayWindow;
    const { mask, ...r } = regionGrow(this.image(), dims, seed, { spacing, minTol: dw ? 0.08 * (dw[1] - dw[0]) : 40, maxMm: this.growMm });
    if (r.voxels) {
      const before = Uint8Array.from(this.draft());
      const next = Uint8Array.from(before);
      for (let i = 0; i < mask.length; i++) if (mask[i]) next[i] = subtract ? 0 : 1;
      this.replaceDraft(next, before);
      this.engine.render();
    }
    this.onGrow?.(r);
    return r;
  }

  clearDraft(): void {
    const before = this.draft();
    this.replaceDraft(new Uint8Array(before.length), before);
  }

  undo(): void {
    csUtils.HistoryMemo.DefaultHistoryMemo.undo();
    this.engine.render();
  }

  redo(): void {
    csUtils.HistoryMemo.DefaultHistoryMemo.redo();
    this.engine.render();
  }

  listen(cb: CenterListener): void {
    this.onCenter = cb;
  }

  private emitCenter(): void {
    const c = this.center();
    if (c) this.onCenter?.(c);
  }

  private crosshairs(): CrosshairsTool | undefined {
    return ToolGroupManager.getToolGroup(TOOLS)?.getToolInstance(CrosshairsTool.toolName) as
      | CrosshairsTool
      | undefined;
  }

  center(): Types.Point3 | null {
    const c = this.crosshairs()?.toolCenter;
    return c ? ([c[0], c[1], c[2]] as Types.Point3) : null;
  }

  jumpTo(world: Types.Point3): void {
    // CrosshairsTool 5.x moves every camera itself with its own CAMERA_MODIFIED handling
    // suppressed; moving the cameras first let a late handler recompute a stale centre.
    const tool = this.crosshairs();
    if (tool) {
      tool.setToolCenter(world);
      this.engine.render();
      return;
    }
    for (const vp of this.engine.getViewports()) {
      const cam = vp.getCamera();
      const n = cam.viewPlaneNormal!;
      const f = cam.focalPoint!;
      const p = cam.position!;
      const d = (world[0] - f[0]) * n[0] + (world[1] - f[1]) * n[1] + (world[2] - f[2]) * n[2];
      const shift = (a: Types.Point3): Types.Point3 => [a[0] + d * n[0], a[1] + d * n[1], a[2] + d * n[2]];
      vp.setCamera({ focalPoint: shift(f), position: shift(p) });
    }
    this.engine.render();
  }

  worldAt(viewId: ViewId, clientX: number, clientY: number): Types.Point3 {
    const vp = this.engine.getViewport(viewId);
    const r = vp.element.getBoundingClientRect();
    return vp.canvasToWorld([clientX - r.left, clientY - r.top]);
  }

  /** Called after every render of the view (the crosshair tool moves cameras silently). */
  onRendered(viewId: ViewId, cb: () => void): () => void {
    const el = this.engine.getViewport(viewId).element;
    el.addEventListener(csEnums.Events.IMAGE_RENDERED, cb);
    return () => el.removeEventListener(csEnums.Events.IMAGE_RENDERED, cb);
  }

  axialZ(): number | null {
    return this.engine.getViewport("axial").getCamera().focalPoint?.[2] ?? null;
  }

  canvasAt(viewId: ViewId, world: Types.Point3): [number, number] {
    const [x, y] = this.engine.getViewport(viewId).worldToCanvas(world);
    return [x, y];
  }

  clientAt(viewId: ViewId, world: Types.Point3): [number, number] {
    const vp = this.engine.getViewport(viewId);
    const r = vp.element.getBoundingClientRect();
    const [x, y] = vp.worldToCanvas(world);
    return [r.left + x, r.top + y];
  }

  labelAt(world: Types.Point3): number {
    return toolUtils.segmentation.getSegmentIndexAtWorldPoint(SEG, world, {
      viewport: this.engine.getViewport("axial"),
    }) ?? 0;
  }

  setDisplayWindow(w: number[] | null): void {
    this.displayWindow = w;
    this.resetWindow();
  }

  /** CT: abdomen preset. MR: the case's percentile range (MR signal has no absolute scale). */
  resetWindow(): void {
    if (this.displayWindow) this.setRange(this.displayWindow[0], this.displayWindow[1]);
    else this.setPreset("abdomen");
  }

  setPreset(name: Preset): void {
    const { window: w, level } = PRESETS[name];
    const { lower, upper } = csUtils.windowLevel.toLowHighRange(w, level);
    this.setRange(lower, upper);
  }

  setRange(lower: number, upper: number): void {
    const voiRange = { lower, upper };
    for (const vp of this.engine.getViewports()) {
      (vp as Types.IVolumeViewport).setProperties({ voiRange }, this.ctId);
    }
    this.engine.render();
  }

  voi(viewId: ViewId): { lower: number; upper: number } | null {
    const vp = this.engine.getViewport(viewId) as Types.IVolumeViewport;
    return vp.getProperties(this.ctId)?.voiRange ?? null;
  }

  highlight(labelId: number): void {
    this.selected = labelId;
    for (const v of VIEWS) {
      for (const l of this.labels) {
        const alpha = labelId === 0 || l.id === labelId ? 170 : 35;
        for (const seg of [SEG, ...[...this.predVolumes.keys()].map(predSeg)]) {
          segmentation.config.color.setSegmentIndexColor(v.id, seg, l.id, [...hexToRgb(l.color), alpha]);
        }
      }
    }
    this.engine.render();
  }

  get selectedLabel(): number {
    return this.selected;
  }

  destroy(): void {
    ToolGroupManager.destroyToolGroup(TOOLS);
    segmentation.removeAllSegmentations();
    this.engine.destroy();
    cache.purgeCache();
  }
}
