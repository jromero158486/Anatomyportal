import { GpuMarchingCubes } from "./gpumc";
import { soupToSmoothSurface } from "./mc";
import { cropMask, surfaceFromMask, type Affine, type Surface, type Vec3 } from "./surface";

export type MeshEngine = "wgsl" | "vtk.js";
export type MeshPref = "auto" | "vtk.js";
export type LiveMesh = { surf: Surface | null; engine: MeshEngine; ms: number };

let gpu: Promise<GpuMarchingCubes | null> | null = null;
let gpuBroken = false;
const liveGpu = () => (gpu ??= GpuMarchingCubes.create().catch(() => null));

/** ``?mesh=vtk.js`` forces the CPU path (for comparisons). */
export const meshPref = (search: string): MeshPref =>
  new URLSearchParams(search).get("mesh") === "vtk.js" ? "vtk.js" : "auto";

export async function liveSurface(mask: ArrayLike<number>, dims: Vec3, affine: Affine, pref: MeshPref): Promise<LiveMesh> {
  const t0 = performance.now();
  // Crop synchronously: the draft buffer keeps changing while the GPU works.
  const c = cropMask(mask, dims);
  const g = pref === "auto" && !gpuBroken ? await liveGpu() : null;
  if (g) {
    if (!c) return { surf: null, engine: "wgsl", ms: performance.now() - t0 };
    try {
      const { soup } = await g.run(c.crop, c.size);
      return { surf: soup.length ? soupToSmoothSurface(soup, c.lo, affine) : null, engine: "wgsl", ms: performance.now() - t0 };
    } catch (e) {
      gpuBroken = true;
      console.warn("WGSL marching cubes failed, using vtk.js", e);
    }
  }
  return { surf: surfaceFromMask(mask, dims, affine), engine: "vtk.js", ms: performance.now() - t0 };
}
