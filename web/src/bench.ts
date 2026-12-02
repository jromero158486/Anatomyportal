// Marching-cubes benchmark page (bench.html): vtk.js and plain-JS CPU, WebGL2 classify + CPU emit,
// WGSL compute. Every method must produce the same mesh (triangle count and enclosed volume).
import vtkDataArray from "@kitware/vtk.js/Common/Core/DataArray";
import vtkImageData from "@kitware/vtk.js/Common/DataModel/ImageData";
import vtkImageMarchingCubes from "@kitware/vtk.js/Filters/General/ImageMarchingCubes";
import { GpuMarchingCubes } from "./gpumc";
import { Gl2MarchingCubes } from "./gl2mc";
import { fingerprint, mcCpu, type Vec3 } from "./mc";
import { meshVolume } from "./surface";

export type BenchRow = { n: number; method: string; coldMs: number; medianMs: number; tris: number; volume: number; detail?: object };
export type BenchResult = { done: boolean; adapter: string | null; renderer: string | null; agent: string; rows: BenchRow[]; error?: string };
declare global {
  interface Window {
    __bench?: BenchResult;
  }
}

/** Three overlapping ellipsoids, a binary organ-like mask of n^3 voxels. */
export function blobs(n: number): Float32Array<ArrayBuffer> {
  const f = new Float32Array(n ** 3);
  const e = [
    [0.42, 0.45, 0.5, 0.3, 0.22, 0.28],
    [0.62, 0.55, 0.45, 0.18, 0.25, 0.2],
    [0.5, 0.35, 0.65, 0.12, 0.12, 0.2],
  ];
  for (let k = 0; k < n; k++)
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++)
        for (const [cx, cy, cz, rx, ry, rz] of e)
          if (((i / n - cx) / rx) ** 2 + ((j / n - cy) / ry) ** 2 + ((k / n - cz) / rz) ** 2 <= 1) f[i + n * (j + n * k)] = 1;
  return f;
}

function vtkMc(field: Float32Array, size: Vec3): { tris: number; volume: number } {
  const image = vtkImageData.newInstance();
  image.setDimensions(size);
  image.getPointData().setScalars(vtkDataArray.newInstance({ name: "m", values: field }));
  const mc = vtkImageMarchingCubes.newInstance({ contourValue: 0.5, computeNormals: false, mergePoints: true });
  mc.setInputData(image);
  const poly = mc.getOutputData();
  const cells = poly.getPolys().getData() as Uint32Array;
  const idx = new Uint32Array((cells.length / 4) * 3);
  for (let t = 0; t < cells.length / 4; t++) idx.set(cells.subarray(4 * t + 1, 4 * t + 4), 3 * t);
  return { tris: idx.length / 3, volume: meshVolume(poly.getPoints().getData() as Float32Array, idx) };
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function main(): Promise<void> {
  const q = new URLSearchParams(location.search);
  const sizes = (q.get("sizes") ?? "64,128,192").split(",").map(Number);
  const reps = Number(q.get("reps") ?? 3);
  const gpu = await GpuMarchingCubes.create().catch(() => null);
  const gl2 = Gl2MarchingCubes.create();
  const res: BenchResult = { done: false, adapter: gpu?.adapter ?? null, renderer: gl2?.renderer ?? null, agent: navigator.userAgent, rows: [] };
  window.__bench = res;
  const methods: [string, (f: Float32Array<ArrayBuffer>, s: Vec3) => Promise<{ tris: number; volume: number; detail?: object }>][] = [
    ["cpu-vtk.js", async (f, s) => vtkMc(f, s)],
    ["cpu-js", async (f, s) => fingerprint(mcCpu(f, s))],
  ];
  if (gl2) methods.push(["webgl2", async (f, s) => { const r = gl2.run(f, s); return { ...fingerprint(r.soup), detail: r.ms }; }]);
  if (gpu) methods.push(["webgpu", async (f, s) => { const r = await gpu.run(f, s); return { ...fingerprint(r.soup), detail: r.ms }; }]);
  for (const n of sizes) {
    const field = blobs(n);
    for (const [method, fn] of methods) {
      const times: number[] = [];
      let last: { tris: number; volume: number; detail?: object } = { tris: 0, volume: 0 };
      for (let r = 0; r <= reps; r++) {
        const t = performance.now();
        last = await fn(field, [n, n, n]);
        times.push(performance.now() - t);
      }
      res.rows.push({ n, method, coldMs: times[0], medianMs: median(times.slice(1)), tris: last.tris, volume: last.volume, detail: last.detail });
      render(res);
    }
  }
  res.done = true;
  render(res);
}

function render(r: BenchResult): void {
  const status = document.getElementById("status")!;
  const emulated = /swiftshader/i.test(`${r.adapter} ${r.renderer}`);
  status.textContent =
    `${r.done ? "done" : "running…"} · WebGPU: ${r.adapter ?? "unavailable"} · WebGL2: ${r.renderer ?? "unavailable"}` +
    (emulated ? " · SwiftShader is a CPU emulation: these GPU timings are not GPU performance." : "") +
    (r.error ? ` · error: ${r.error}` : "");
  let table = document.querySelector("table");
  if (!table) table = document.body.appendChild(document.createElement("table"));
  table.innerHTML =
    "<tr><th>method</th><th>grid</th><th>cold ms</th><th>median ms</th><th>triangles</th><th>volume (voxel³)</th></tr>" +
    r.rows
      .map((x) => `<tr><td>${x.method}</td><td>${x.n}³</td><td>${x.coldMs.toFixed(1)}</td><td>${x.medianMs.toFixed(1)}</td><td>${x.tris}</td><td>${x.volume.toFixed(1)}</td></tr>`)
      .join("");
}

main().catch((e: unknown) => {
  window.__bench = { ...(window.__bench ?? { adapter: null, renderer: null, agent: "", rows: [] }), done: true, error: String(e) };
  render(window.__bench);
});
