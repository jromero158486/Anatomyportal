import { useEffect, useReducer } from "react";
import type { CryoSlice } from "./api";
import type { SliceViewer } from "./slices";

/** World z of the CT axial plane the photograph was resampled onto. */
export const planeZ = (s: CryoSlice): number => s.corners_lps[0][2];

export function nearestCryo(slices: CryoSlice[], z: number, tol = 1.6): CryoSlice | null {
  let best: CryoSlice | null = null;
  for (const s of slices) if (Math.abs(planeZ(s) - z) <= tol && (!best || Math.abs(planeZ(s) - z) < Math.abs(planeZ(best) - z))) best = s;
  return best;
}

/** Next cryosection above (dir 1) or below (dir -1) z, or the nearest one (dir 0). */
export function stepCryo(slices: CryoSlice[], z: number, dir: -1 | 0 | 1): CryoSlice | null {
  if (!slices.length) return null;
  const sorted = [...slices].sort((a, b) => planeZ(a) - planeZ(b));
  if (dir > 0) return sorted.find((s) => planeZ(s) > z + 0.5) ?? sorted[sorted.length - 1];
  if (dir < 0) return [...sorted].reverse().find((s) => planeZ(s) < z - 0.5) ?? sorted[0];
  return sorted.reduce((a, b) => (Math.abs(planeZ(b) - z) < Math.abs(planeZ(a) - z) ? b : a));
}

/** CSS matrix mapping a w x h image onto canvas points of its top-left, top-right, bottom-left edges. */
export function cssMatrix(p0: number[], p1: number[], p2: number[], w: number, h: number): string {
  const a = (p1[0] - p0[0]) / w, b = (p1[1] - p0[1]) / w;
  const c = (p2[0] - p0[0]) / h, d = (p2[1] - p0[1]) / h;
  return `matrix(${a}, ${b}, ${c}, ${d}, ${p0[0]}, ${p0[1]})`;
}

type Props = { viewer: SliceViewer | null; slices: CryoSlice[]; opacity: number };

/** The aligned photograph of the current axial slice, drawn over the axial CT view. */
export function CryoOverlay({ viewer, slices, opacity }: Props) {
  const [, redraw] = useReducer((n: number) => n + 1, 0);
  useEffect(() => {
    if (!viewer) return;
    const off = viewer.onRendered("axial", redraw);
    window.addEventListener("resize", redraw);
    return () => (off(), window.removeEventListener("resize", redraw));
  }, [viewer]);
  const z = viewer?.axialZ();
  const s = viewer && z != null ? nearestCryo(slices, z) : null;
  if (!viewer || !s) return null;
  const [p0, p1, p2] = s.corners_lps.map((p) => viewer.canvasAt("axial", p as [number, number, number]));
  return (
    <img
      data-testid="cryo"
      data-name={s.name}
      alt={`Cryosection ${s.name}`}
      src={s.file}
      onLoad={redraw}
      style={{ position: "absolute", left: 0, top: 0, transformOrigin: "0 0", pointerEvents: "none", opacity }}
      ref={(el) => {
        if (el?.naturalWidth) el.style.transform = cssMatrix(p0, p1, p2, el.naturalWidth, el.naturalHeight);
      }}
    />
  );
}
