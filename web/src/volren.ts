import type { Affine, Vec3 } from "./surface";

/** Transfer-function control point: [value, r, g, b, alpha] (rgb and alpha in 0..1). */
export type TfPoint = [number, number, number, number, number];
export type Tf = { name: string; points: TfPoint[] };

// HU range quantised into the 8-bit texture (12 HU per step).
export const CT_RANGE: [number, number] = [-1000, 2000];

export const CT_TF: Record<"abdomen" | "bone" | "lung", Tf> = {
  abdomen: {
    name: "soft tissue",
    points: [
      [-200, 0, 0, 0, 0],
      [-60, 0.85, 0.65, 0.45, 0.01],
      [20, 0.75, 0.3, 0.25, 0.05],
      [90, 0.9, 0.45, 0.4, 0.12],
      [200, 1, 0.75, 0.65, 0.25],
      [400, 1, 0.95, 0.85, 0.7],
      [1200, 1, 1, 0.95, 0.9],
    ],
  },
  bone: {
    name: "bone",
    points: [
      [150, 0, 0, 0, 0],
      [250, 0.9, 0.75, 0.6, 0.15],
      [500, 1, 0.95, 0.85, 0.8],
      [1500, 1, 1, 1, 0.95],
    ],
  },
  lung: {
    name: "lung",
    points: [
      [-1000, 0, 0, 0, 0],
      [-920, 0.4, 0.6, 0.9, 0],
      [-750, 0.5, 0.7, 1, 0.06],
      [-450, 0.6, 0.8, 1, 0.02],
      [-200, 0, 0, 0, 0],
      [250, 0.9, 0.8, 0.65, 0.1],
      [600, 1, 1, 0.9, 0.8],
    ],
  },
};

/** MR has no physical units: ramp over the case's percentile display window. */
export function mrTf([lo, hi]: [number, number]): Tf {
  const at = (f: number) => lo + f * (hi - lo);
  return {
    name: "MR signal",
    points: [
      [at(0.15), 0, 0, 0, 0],
      [at(0.4), 0.7, 0.6, 0.55, 0.03],
      [at(0.75), 0.95, 0.85, 0.75, 0.15],
      [at(1.1), 1, 1, 1, 0.6],
    ],
  };
}

/** 256-entry RGBA8 lookup over [lo, hi] by linear interpolation of the control points. */
export function buildLut(tf: Tf, [lo, hi]: [number, number]): Uint8Array<ArrayBuffer> {
  const pts = [...tf.points].sort((a, b) => a[0] - b[0]);
  const lut = new Uint8Array(256 * 4);
  for (let k = 0; k < 256; k++) {
    const v = lo + (k / 255) * (hi - lo);
    let c: number[];
    if (v <= pts[0][0]) c = pts[0].slice(1);
    else if (v >= pts[pts.length - 1][0]) c = pts[pts.length - 1].slice(1);
    else {
      const i = pts.findIndex((p) => p[0] > v);
      const [a, b] = [pts[i - 1], pts[i]];
      const s = (v - a[0]) / (b[0] - a[0]);
      c = [1, 2, 3, 4].map((j) => a[j] + s * (b[j] - a[j]));
    }
    for (let j = 0; j < 4; j++) lut[4 * k + j] = Math.round(255 * Math.min(1, Math.max(0, c[j])));
  }
  return lut;
}

export function quantize(data: ArrayLike<number>, [lo, hi]: [number, number]): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(data.length);
  const s = 255 / (hi - lo);
  for (let i = 0; i < data.length; i++) out[i] = Math.min(255, Math.max(0, Math.round((data[i] - lo) * s)));
  return out;
}

/** Inverse of a row-major 4×4 matrix (null if singular). */
export function invert4(m: readonly number[]): number[] | null {
  const inv = new Array<number>(16);
  const a = (r: number, c: number) => m[4 * r + c];
  // Cofactor expansion.
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++) {
      const rows = [0, 1, 2, 3].filter((x) => x !== c);
      const cols = [0, 1, 2, 3].filter((x) => x !== r);
      const d =
        a(rows[0], cols[0]) * (a(rows[1], cols[1]) * a(rows[2], cols[2]) - a(rows[1], cols[2]) * a(rows[2], cols[1])) -
        a(rows[0], cols[1]) * (a(rows[1], cols[0]) * a(rows[2], cols[2]) - a(rows[1], cols[2]) * a(rows[2], cols[0])) +
        a(rows[0], cols[2]) * (a(rows[1], cols[0]) * a(rows[2], cols[1]) - a(rows[1], cols[1]) * a(rows[2], cols[0]));
      inv[4 * r + c] = ((r + c) % 2 ? -1 : 1) * d;
    }
  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (!det) return null;
  return inv.map((x) => x / det);
}

/** Voxel spacing (mm) = column norms of the index→world affine. */
export const spacingOf = (affine: Affine): Vec3 =>
  [0, 1, 2].map((c) => Math.hypot(affine[c], affine[4 + c], affine[8 + c])) as Vec3;

const transpose = (m: readonly number[]) => [0, 1, 2, 3].flatMap((c) => [0, 1, 2, 3].map((r) => m[4 * r + c]));

const WGSL = /* wgsl */ `
struct U {
  clipToWorld: mat4x4f,
  worldToIndex: mat4x4f,
  dims: vec3f, stepMm: f32,
  hl: vec4f,
  bg: vec4f,
  refMm: f32, p0: f32, p1: f32, p2: f32,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var lut: texture_2d<f32>;
@group(0) @binding(4) var labels: texture_3d<u32>;

struct VOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f }

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return VOut(vec4f(p, 0.0, 1.0), p);
}

fn sampleAt(tc: vec3f) -> f32 { return textureSampleLevel(vol, samp, tc, 0.0).r; }

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let a = u.clipToWorld * vec4f(in.ndc, -1.0, 1.0);
  let b = u.clipToWorld * vec4f(in.ndc, 1.0, 1.0);
  let p0 = a.xyz / a.w;
  let dir = normalize(b.xyz / b.w - p0);
  let oi = (u.worldToIndex * vec4f(p0, 1.0)).xyz;
  let di = (u.worldToIndex * vec4f(dir, 0.0)).xyz;
  let inv = select(vec3f(1e30), 1.0 / di, abs(di) > vec3f(1e-12));
  let ta = (vec3f(-0.5) - oi) * inv;
  let tb = (u.dims - vec3f(0.5) - oi) * inv;
  let lo = min(ta, tb);
  let hi = max(ta, tb);
  let t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
  let t1 = min(min(hi.x, hi.y), hi.z);
  if (t1 <= t0) { return u.bg; }
  let jitter = fract(sin(dot(in.pos.xy, vec2f(12.9898, 78.233))) * 43758.5453);
  let texel = 1.0 / u.dims;
  let view = normalize(di);
  var acc = vec4f(0.0);
  var t = t0 + jitter * u.stepMm;
  for (var n = 0; n < 2048; n++) {
    if (t > t1 || acc.a > 0.97) { break; }
    let pi = oi + t * di;
    let tc = (pi + vec3f(0.5)) * texel;
    var c = textureSampleLevel(lut, samp, vec2f(sampleAt(tc), 0.5), 0.0);
    if (u.hl.w > 0.0) {
      let lab = textureLoad(labels, vec3i(clamp(round(pi), vec3f(0.0), u.dims - vec3f(1.0))), 0).r;
      if (lab == u32(u.hl.w)) { c = vec4f(mix(c.rgb, u.hl.rgb, 0.75), max(c.a, 0.3)); }
    }
    if (c.a > 0.002) {
      let g = vec3f(
        sampleAt(tc + vec3f(texel.x, 0.0, 0.0)) - sampleAt(tc - vec3f(texel.x, 0.0, 0.0)),
        sampleAt(tc + vec3f(0.0, texel.y, 0.0)) - sampleAt(tc - vec3f(0.0, texel.y, 0.0)),
        sampleAt(tc + vec3f(0.0, 0.0, texel.z)) - sampleAt(tc - vec3f(0.0, 0.0, texel.z)));
      let len = length(g);
      let shade = select(1.0, 0.3 + 0.7 * abs(dot(g / len, view)), len > 1e-4);
      let alpha = 1.0 - pow(1.0 - c.a, u.stepMm / u.refMm);
      acc = vec4f(acc.rgb + (1.0 - acc.a) * alpha * c.rgb * shade, acc.a + (1.0 - acc.a) * alpha);
    }
    t += u.stepMm;
  }
  return vec4f(acc.rgb + (1.0 - acc.a) * u.bg.rgb, 1.0);
}`;

export type VolumeInput = { data: Uint8Array<ArrayBuffer>; labels: Uint8Array<ArrayBuffer> | null; dims: Vec3; affine: Affine };

/**
 * Render to an offscreen texture and read back into a 2D canvas to avoid the
 * WebGPU canvas presentation crash observed with Chromium's SwiftShader.
 */
export class GpuVolume {
  private bind: GPUBindGroup | null = null;
  private uniform: GPUBuffer;
  private lutTex: GPUTexture;
  private textures: GPUTexture[] = [];
  private target: { tex: GPUTexture; buf: GPUBuffer; w: number; h: number; row: number } | null = null;
  private worldToIndex: number[] = [];
  private dims: Vec3 = [1, 1, 1];
  private stepMm = 1;
  private refMm = 1;
  private hl: [number, number, number, number] = [0, 0, 0, 0];
  private hasLabels = false;
  private queue: Promise<number> = Promise.resolve(0);
  private dead = false;

  private constructor(
    private readonly device: GPUDevice,
    private readonly ctx: CanvasRenderingContext2D,
    private readonly pipeline: GPURenderPipeline,
    private readonly sampler: GPUSampler,
    readonly adapter: string,
    readonly bg: [number, number, number],
  ) {
    this.uniform = device.createBuffer({ size: 192, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lutTex = device.createTexture({ size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  }

  static async create(canvas: HTMLCanvasElement, bg: [number, number, number]): Promise<GpuVolume | null> {
    const adapter = await navigator.gpu?.requestAdapter();
    const ctx = canvas.getContext("2d");
    if (!adapter || !ctx) return null;
    const device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (e) => console.error("volume GPU error", (e as GPUUncapturedErrorEvent).error.message));
    const module = device.createShaderModule({ code: WGSL });
    const pipeline = await device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
      primitive: { topology: "triangle-list" },
    });
    const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    const info = adapter.info;
    return new GpuVolume(device, ctx, pipeline, sampler, [info?.vendor, info?.architecture].filter(Boolean).join(" "), bg);
  }

  setVolume({ data, labels, dims, affine }: VolumeInput): void {
    const d = this.device;
    const tex3 = (format: GPUTextureFormat, bytes: Uint8Array<ArrayBuffer>, size: Vec3) => {
      const t = d.createTexture({ size, dimension: "3d", format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: t }, bytes, { bytesPerRow: size[0], rowsPerImage: size[1] }, size);
      return t;
    };
    for (const t of this.textures) t.destroy();
    const vol = tex3("r8unorm", data, dims);
    const lab = labels ? tex3("r8uint", labels, dims) : tex3("r8uint", new Uint8Array(1), [1, 1, 1]);
    this.textures = [vol, lab];
    this.hasLabels = !!labels;
    this.dims = dims;
    this.worldToIndex = invert4(affine)!;
    this.refMm = Math.min(...spacingOf(affine));
    this.stepMm = 0.8 * this.refMm;
    this.bind = d.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniform } },
        { binding: 1, resource: vol.createView() },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: this.lutTex.createView() },
        { binding: 4, resource: lab.createView() },
      ],
    });
  }

  setLut(lut: Uint8Array<ArrayBuffer>): void {
    this.device.queue.writeTexture({ texture: this.lutTex }, lut, { bytesPerRow: 1024 }, [256, 1]);
  }

  /** Tint voxels of reference label `id` (0 = none). */
  setHighlight(id: number, rgb: [number, number, number]): void {
    this.hl = [...rgb, id];
  }

  /** Draw one frame for a row-major world→clip matrix into the canvas; returns frame time in ms. */
  render(worldToClip: readonly number[]): Promise<number> {
    const next = this.queue.then(() => this.frame(worldToClip));
    this.queue = next.catch(() => 0);
    return next;
  }

  private async frame(worldToClip: readonly number[]): Promise<number> {
    const clipToWorld = invert4(worldToClip);
    if (this.dead || !this.bind || !clipToWorld) return 0;
    const t0 = performance.now();
    const { width: w, height: h } = this.ctx.canvas;
    if (!this.target || this.target.w !== w || this.target.h !== h) {
      this.target?.tex.destroy();
      this.target?.buf.destroy();
      const row = Math.ceil((4 * w) / 256) * 256;
      this.target = {
        tex: this.device.createTexture({ size: [w, h], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }),
        buf: this.device.createBuffer({ size: row * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
        w,
        h,
        row,
      };
    }
    const t = this.target;
    const u = new Float32Array(48);
    u.set(transpose(clipToWorld), 0);
    u.set(transpose(this.worldToIndex), 16);
    u.set([...this.dims, this.stepMm], 32);
    u.set(this.hasLabels ? this.hl : [0, 0, 0, 0], 36);
    u.set([...this.bg, 1], 40);
    u.set([this.refMm, 0, 0, 0], 44);
    const d = this.device;
    d.queue.writeBuffer(this.uniform, 0, u);
    const enc = d.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: t.tex.createView(), loadOp: "clear", storeOp: "store", clearValue: [...this.bg, 1] }] });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({ texture: t.tex }, { buffer: t.buf, bytesPerRow: t.row }, [w, h]);
    d.queue.submit([enc.finish()]);
    await t.buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(t.buf.getMappedRange());
    const img = new ImageData(w, h);
    for (let y = 0; y < h; y++) img.data.set(src.subarray(y * t.row, y * t.row + 4 * w), 4 * w * y);
    t.buf.unmap();
    this.ctx.putImageData(img, 0, 0);
    return performance.now() - t0;
  }

  /** Frees GPU resources once any in-flight frame has been read back. */
  destroy(): void {
    this.dead = true;
    void this.queue.then(() => {
      for (const t of this.textures) t.destroy();
      this.target?.tex.destroy();
      this.target?.buf.destroy();
      this.lutTex.destroy();
      this.uniform.destroy();
      this.device.destroy();
    });
  }
}
