import { describe, expect, it, vi } from "vitest";
import { hexToRgb, loadMeshes, type CaseDetail } from "./api";

async function gzip(bytes: Uint8Array<ArrayBuffer>): Promise<ArrayBuffer> {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

describe("loadMeshes", () => {
  it("decodes positions, normals and indices at manifest offsets", async () => {
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const idx = new Uint32Array([0, 1, 2]);
    const pad = new Uint8Array(8);
    const blob = new Uint8Array([...pad, ...new Uint8Array(pos.buffer), ...new Uint8Array(nrm.buffer), ...new Uint8Array(idx.buffer)]);
    const gz = await gzip(blob);
    vi.stubGlobal("fetch", async () => new Response(gz));
    const c = {
      files: { "meshes.bin.gz": "/m" },
      meshes: {
        space: "LPS",
        meshes: [{ id: 5, name: "liver", color: "#ff0000", offset: 8, points: 3, triangles: 1 }],
      },
    } as unknown as CaseDetail;
    const [m] = await loadMeshes(c);
    expect(Array.from(m.positions)).toEqual(Array.from(pos));
    expect(Array.from(m.normals)).toEqual(Array.from(nrm));
    expect(Array.from(m.indices)).toEqual([0, 1, 2]);
  });
});

it("parses hex colours", () => {
  expect(hexToRgb("#c86432")).toEqual([200, 100, 50]);
});
