
export type MaskStats = {
  voxels: number;
  ml: number;
  /** Voxels of the reference structure (0 when no reference is chosen). */
  refVoxels: number;
  /** Dice vs the dataset reference mask (manual or model-generated; see the case attribution). */
  dice: number | null;
};

export function maskStats(
  mask: ArrayLike<number>,
  voxelMl: number,
  ref?: ArrayLike<number> | null,
  refId = 0,
): MaskStats {
  let voxels = 0;
  let refVoxels = 0;
  let both = 0;
  const useRef = !!ref && refId > 0;
  for (let i = 0; i < mask.length; i++) {
    const m = mask[i] > 0;
    if (m) voxels++;
    if (useRef && ref![i] === refId) {
      refVoxels++;
      if (m) both++;
    }
  }
  const total = voxels + refVoxels;
  return { voxels, ml: voxels * voxelMl, refVoxels, dice: useRef && total ? (2 * both) / total : null };
}

export function toBinaryMask(mask: ArrayLike<number>): Uint8Array {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) out[i] = mask[i] > 0 ? 1 : 0;
  return out;
}
