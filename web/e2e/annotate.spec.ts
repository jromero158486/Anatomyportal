import { writeFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

type P3 = [number, number, number];
type Draft = { voxels: number; ml: number; meshMl: number; dice: number | null; ref: number };
type Saved = { voxels: number; volume_ml: number; interpolated: boolean; reference: { name: string; dice: number } };
type Ap = {
  status: string;
  busy: boolean;
  draft: Draft;
  saved: Saved | null;
  meshes: { id: number; name: string; centroid_lps: P3 }[];
  select(id: number): void;
  jumpTo(w: P3): void;
  clientAt(view: string, w: P3): [number, number];
  setBrushSize(mm: number): void;
  seeds(): Record<string, number[]>;
  undo(): void;
  draftTriangles(): number;
  backend: string | null;
  meshBoth(): Promise<{ engine: string; ml: number; tris: number }[]>;
  draftProfile(): [number, number][][];
};
declare const window: Window & { __ap: Ap };

const CASE = process.env.AP_CASE ?? "phantom";
const SHOTS = process.env.AP_SHOTS ?? "../var/shots";

async function open(page: Page) {
  const external: string[] = [];
  const errors: string[] = [];
  page.on("request", (r) => {
    const u = new URL(r.url());
    if (!["127.0.0.1", "localhost"].includes(u.hostname) && u.protocol.startsWith("http")) external.push(r.url());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(`/?case=${CASE}`);
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  await page.waitForTimeout(500);
  return { external, errors };
}

const draft = (page: Page) => page.evaluate(() => window.__ap.draft);

// Stats are debounced after each edit: wait until they describe the live mask.
async function settled(page: Page): Promise<Draft> {
  await expect
    .poll(() =>
      page.evaluate(() => {
        const live = window.__ap.draftProfile()[0].reduce((n, [, c]) => n + c, 0);
        return live > 0 && live === window.__ap.draft.voxels;
      }),
    )
    .toBe(true);
  await page.waitForTimeout(400);
  return draft(page);
}

test("draw on three slices, interpolate, live volume/Dice/mesh, save and undo", async ({ page }) => {
  test.setTimeout(240_000);
  const { external, errors } = await open(page);
  const liver = (await page.evaluate(() => window.__ap.meshes)).find((m) => m.name === "liver")!;
  await page.evaluate((id) => window.__ap.select(id), liver.id);
  await page.getByRole("button", { name: "Brush" }).click();
  await page.evaluate(() => window.__ap.setBrushSize(16));

  const [x, y, z] = liver.centroid_lps;
  for (const dz of [-15, 0, 15]) {
    await page.evaluate((w) => window.__ap.jumpTo(w), [x, y, z + dz] as P3);
    const [cx, cy] = await page.evaluate((w) => window.__ap.clientAt("axial", w), [x, y, z + dz] as P3);
    await page.mouse.move(cx - 30, cy - 20);
    await page.mouse.down();
    for (let t = 0; t <= 12; t++) await page.mouse.move(cx - 30 + t * 5, cy - 20 + (t % 2) * 40, { steps: 3 });
    await page.mouse.up();
  }
  await expect.poll(async () => (await draft(page)).voxels).toBeGreaterThan(0);
  const seeds = await page.evaluate(() => window.__ap.seeds());
  expect(new Set(seeds.axial).size).toBe(3);
  await expect(page.getByTestId("draft")).toContainText(/mL · Dice \d\.\d\d vs liver/);
  const drawn = await settled(page);
  expect(drawn.ref).toBe(liver.id);
  expect(drawn.dice).toBeGreaterThan(0);

  // The voxel axis that holds exactly the three drawn slices is the one being interpolated.
  const before = await page.evaluate(() => window.__ap.draftProfile());
  const axis = before.findIndex((p) => p.length === 3);
  expect(axis).toBeGreaterThanOrEqual(0);
  const [lo, hi] = [before[axis][0][0], before[axis][2][0]];

  await page.getByRole("button", { name: "Interpolate" }).click();
  await expect
    .poll(async () => (await page.evaluate(() => window.__ap.draftProfile()))[axis].length, { timeout: 120_000 })
    .toBe(hi - lo + 1);
  await expect.poll(() => page.evaluate(() => window.__ap.busy)).toBe(false);
  expect((await settled(page)).voxels).toBeGreaterThan(drawn.voxels);
  const filled = await draft(page);
  expect(filled.dice!).toBeGreaterThan(drawn.dice!);
  expect(await page.evaluate(() => window.__ap.draftTriangles())).toBeGreaterThan(100);
  expect(Math.abs(filled.meshMl - filled.ml) / filled.ml).toBeLessThan(0.35);
  const backend = await page.evaluate(() => window.__ap.backend);
  await expect(page.getByTestId("mesh-engine")).toContainText(backend === "webgpu" ? /WGSL \d+ ms/ : /vtk\.js \d+ ms/);
  const [live, vtk] = await page.evaluate(() => window.__ap.meshBoth());
  expect(vtk.engine).toBe("vtk.js");
  expect(live.engine).toBe(backend === "webgpu" ? "wgsl" : "vtk.js");
  expect(Math.abs(live.ml - vtk.ml) / vtk.ml).toBeLessThan(1e-3);
  expect(live.tris).toBe(vtk.tris);

  await page.getByRole("button", { name: "Save" }).click();
  await expect.poll(() => page.evaluate(() => window.__ap.saved), { timeout: 30_000 }).not.toBeNull();
  const saved = (await page.evaluate(() => window.__ap.saved))!;
  // The server re-derives the mask on the case's NIfTI grid; equal Dice proves the geometry round-trip.
  expect(saved.voxels).toBe(filled.voxels);
  expect(saved.interpolated).toBe(true);
  expect(saved.reference.name).toBe("liver");
  expect(saved.reference.dice).toBeCloseTo(filled.dice!, 6);
  await page.screenshot({ path: `${SHOTS}/m2-${CASE}-annotate.png` });
  writeFileSync(`${SHOTS}/m2-${CASE}-stats.json`, JSON.stringify({ case: CASE, seeds, drawn, filled, saved }, null, 2));

  await page.evaluate(() => window.__ap.undo());
  await expect.poll(async () => (await draft(page)).voxels).toBe(drawn.voxels);
  await page.keyboard.press("Escape");
  expect(external, "no CDN / third-party requests (ITK-Wasm served locally)").toEqual([]);
  expect(errors).toEqual([]);
});

test("eraser removes drawn voxels", async ({ page }) => {
  await open(page);
  const liver = (await page.evaluate(() => window.__ap.meshes)).find((m) => m.name === "liver")!;
  await page.evaluate((w) => window.__ap.jumpTo(w), liver.centroid_lps);
  const [cx, cy] = await page.evaluate((w) => window.__ap.clientAt("axial", w), liver.centroid_lps);
  await page.keyboard.press("b");
  await page.evaluate(() => window.__ap.setBrushSize(20));
  await page.mouse.click(cx, cy);
  const before = (await settled(page)).voxels;
  await page.keyboard.press("e");
  await page.mouse.click(cx, cy);
  await expect.poll(async () => (await draft(page)).voxels).toBeLessThan(before);
});
