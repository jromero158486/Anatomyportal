// Marching cubes as a WGSL compute shader: one invocation per cell, two passes (count, then emit
// into an exactly sized buffer through an atomic counter).
import { TRI_TABLE, type Vec3 } from "./mc";

const WGSL = /* wgsl */ `
struct Params { nx: u32, ny: u32, nz: u32, iso: f32, emit: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read> tri: array<i32>;
@group(0) @binding(3) var<storage, read_write> counter: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> outv: array<f32>;

var<private> EDGE_A: array<u32, 12> = array<u32, 12>(0u, 1u, 2u, 0u, 4u, 5u, 6u, 4u, 0u, 1u, 2u, 3u);
var<private> EDGE_B: array<u32, 12> = array<u32, 12>(1u, 3u, 3u, 2u, 5u, 7u, 7u, 6u, 4u, 5u, 6u, 7u);
var<private> VERT_MAP: array<u32, 8> = array<u32, 8>(0u, 1u, 3u, 2u, 4u, 5u, 7u, 6u);

fn cornerOf(c: u32) -> vec3u { return vec3u(c & 1u, (c >> 1u) & 1u, c >> 2u); }

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x + 1u >= P.nx || g.y + 1u >= P.ny || g.z + 1u >= P.nz) { return; }
  var v: array<f32, 8>;
  for (var c = 0u; c < 8u; c++) {
    let q = g + cornerOf(c);
    v[c] = field[q.x + P.nx * (q.y + P.ny * q.z)];
  }
  var idx = 0u;
  for (var b = 0u; b < 8u; b++) { if (v[VERT_MAP[b]] >= P.iso) { idx |= 1u << b; } }
  if (idx == 0u || idx == 255u) { return; }
  var n = 0u;
  for (; n < 16u; n++) { if (tri[idx * 16u + n] < 0) { break; } }
  let base = atomicAdd(&counter, n / 3u);
  if (P.emit == 0u) { return; }
  for (var t = 0u; t < n; t++) {
    let e = u32(tri[idx * 16u + t]);
    let a = EDGE_A[e];
    let b = EDGE_B[e];
    let s = (P.iso - v[a]) / (v[b] - v[a]);
    let pa = vec3f(g + cornerOf(a));
    let p = pa + s * (vec3f(g + cornerOf(b)) - pa);
    let o = base * 9u + t * 3u;
    outv[o] = p.x;
    outv[o + 1u] = p.y;
    outv[o + 2u] = p.z;
  }
}`;

export type GpuTiming = { uploadMs: number; countMs: number; emitMs: number; readMs: number; totalMs: number };

export class GpuMarchingCubes {
  private constructor(
    private readonly device: GPUDevice,
    private readonly pipeline: GPUComputePipeline,
    private readonly table: GPUBuffer,
    readonly adapter: string,
  ) {}

  static async create(): Promise<GpuMarchingCubes | null> {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    const module = device.createShaderModule({ code: WGSL });
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
    const table = device.createBuffer({ size: TRI_TABLE.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(table, 0, TRI_TABLE);
    const info = adapter.info;
    return new GpuMarchingCubes(device, pipeline, table, [info?.vendor, info?.architecture].filter(Boolean).join(" "));
  }

  async run(field: Float32Array<ArrayBuffer>, size: Vec3, iso = 0.5): Promise<{ soup: Float32Array; ms: GpuTiming }> {
    const d = this.device;
    const U = GPUBufferUsage;
    const t0 = performance.now();
    const fieldBuf = d.createBuffer({ size: field.byteLength, usage: U.STORAGE | U.COPY_DST });
    d.queue.writeBuffer(fieldBuf, 0, field);
    const params = d.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST });
    const counter = d.createBuffer({ size: 4, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    const counterRead = d.createBuffer({ size: 4, usage: U.MAP_READ | U.COPY_DST });
    const dummy = d.createBuffer({ size: 36, usage: U.STORAGE });
    const setParams = (emit: number) => {
      const p = new DataView(new ArrayBuffer(32));
      size.forEach((n: number, a: number) => p.setUint32(4 * a, n, true));
      p.setFloat32(12, iso, true);
      p.setUint32(16, emit, true);
      d.queue.writeBuffer(params, 0, p.buffer);
      d.queue.writeBuffer(counter, 0, new Uint32Array([0]));
    };
    const encode = (out: GPUBuffer) => {
      const bind = d.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [params, fieldBuf, this.table, counter, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bind);
      const [gx, gy, gz] = size.map((n: number) => Math.ceil((n - 1) / 4));
      pass.dispatchWorkgroups(gx, gy, gz);
      pass.end();
      return enc;
    };
    await d.queue.onSubmittedWorkDone();
    const t1 = performance.now();
    setParams(0);
    let enc = encode(dummy);
    enc.copyBufferToBuffer(counter, 0, counterRead, 0, 4);
    d.queue.submit([enc.finish()]);
    await counterRead.mapAsync(GPUMapMode.READ);
    const tris = new Uint32Array(counterRead.getMappedRange())[0];
    counterRead.unmap();
    const t2 = performance.now();
    const bytes = Math.max(36, tris * 36);
    if (bytes > d.limits.maxStorageBufferBindingSize) throw new Error(`mesh too large for one storage buffer (${bytes} B)`);
    const out = d.createBuffer({ size: bytes, usage: U.STORAGE | U.COPY_SRC });
    const read = d.createBuffer({ size: bytes, usage: U.MAP_READ | U.COPY_DST });
    setParams(1);
    enc = encode(out);
    enc.copyBufferToBuffer(out, 0, read, 0, bytes);
    d.queue.submit([enc.finish()]);
    await d.queue.onSubmittedWorkDone();
    const t3 = performance.now();
    await read.mapAsync(GPUMapMode.READ);
    const soup = new Float32Array(read.getMappedRange().slice(0, tris * 36));
    read.unmap();
    const t4 = performance.now();
    for (const b of [fieldBuf, params, counter, counterRead, dummy, out, read]) b.destroy();
    return { soup, ms: { uploadMs: t1 - t0, countMs: t2 - t1, emitMs: t3 - t2, readMs: t4 - t3, totalMs: t4 - t0 } };
  }
}
