import { describe, expect, it } from "vitest";
import { pairedCase, type CaseIndex } from "./pairing";

const index: CaseIndex = [
  { id: "amos_0008", modality: "CT" },
  { id: "amos_0568", modality: "MRI" },
  { id: "l2r_0002_ct", modality: "CT", subject: "l2r_0002" },
  { id: "l2r_0002_mr", modality: "MRI", subject: "l2r_0002" },
  { id: "l2r_0004_ct", modality: "CT", subject: "l2r_0004" },
  { id: "l2r_0004_mr", modality: "MRI", subject: "l2r_0004" },
];

describe("pairedCase", () => {
  it("prefers the same patient's other scan over the last visited case", () => {
    expect(pairedCase(index, "l2r_0004_ct", "MRI", "amos_0568")).toEqual({
      id: "l2r_0004_mr",
      samePatient: true,
    });
    expect(pairedCase(index, "l2r_0002_mr", "CT")).toEqual({
      id: "l2r_0002_ct",
      samePatient: true,
    });
  });
  it("falls back to the last case of that modality, then the first", () => {
    expect(pairedCase(index, "amos_0008", "MRI", "l2r_0004_mr")).toEqual({
      id: "l2r_0004_mr",
      samePatient: false,
    });
    expect(pairedCase(index, "amos_0008", "MRI")).toEqual({
      id: "amos_0568",
      samePatient: false,
    });
    expect(pairedCase([{ id: "a", modality: "CT" }], "a", "MRI")).toBeNull();
  });
});
