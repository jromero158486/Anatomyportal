import type { Modality } from "./api";

export type CaseIndex = {
  id: string;
  modality: Modality;
  subject?: string | null;
}[];

/** Prefer the same patient's scan when switching modality. */
export function pairedCase(
  index: CaseIndex,
  current: string,
  m: Modality,
  last?: string,
): { id: string; samePatient: boolean } | null {
  const subject = index.find((c) => c.id === current)?.subject;
  const twin = subject
    ? index.find((c) => c.subject === subject && c.modality === m)
    : undefined;
  if (twin) return { id: twin.id, samePatient: true };
  const next = last ?? index.find((c) => c.modality === m)?.id;
  return next ? { id: next, samePatient: false } : null;
}
