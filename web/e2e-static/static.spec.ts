import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { readHeader, readImage } from "nifti-reader-js";

declare const window: Window & { __ap: {
  status: string; select(i: number): void;
  busy: boolean;
  meshes: { id: number; name: string; centroid_lps: [number, number, number] }[];
  grid(): { dims: number[]; affine: number[] };
  draft: { voxels: number };
  draftProfile(): [number, number][][];
  growAt(w: [number, number, number]): void;
} };
const CASE = process.env.AP_CASE ?? "phantom";

test("static demo loads from plain files, without saving, and the quiz works", async ({ page, request }, testInfo) => {
  const errors: string[] = [];
  const failed: string[] = [];
  const writes: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`);
  });
  page.on("request", (r) => {
    if (r.method() !== "GET") writes.push(`${r.method()} ${r.url()}`);
  });

  await page.goto(`?case=${CASE}`);
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  await expect(page.getByRole("button", { name: "Save" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Anatomy Portal", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "About", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "About", exact: true })).toContainText("not intended for clinical diagnosis");
  await page.screenshot({ path: testInfo.outputPath("project-information.png") });
  await page.getByRole("button", { name: "Close project information" }).click();

  await page.keyboard.press("q");
  const quiz = page.getByTestId("quiz");
  await expect(quiz).toContainText("0/0");
  const target = Number(await quiz.getAttribute("data-target"));
  await page.evaluate((id) => window.__ap.select(id), target);
  await expect(quiz).toContainText("1/1");
  await page.keyboard.press("q");
  await page.screenshot({ path: testInfo.outputPath("real-case.png") });

  for (const f of ["NOTICE.txt", "export.json"]) expect((await request.get(f)).ok()).toBe(true);
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
  expect(writes).toEqual([]);
});

test("an annotation downloads with scan geometry and voxel count without an upload", async ({ page }, testInfo) => {
  const writes: string[] = [];
  page.on("request", (r) => { if (r.method() !== "GET") writes.push(r.url()); });
  await page.goto(`?case=${CASE}&mesh=vtk.js`);
  await page.waitForFunction(() => window.__ap?.status === "ready");
  const grid = await page.evaluate(() => window.__ap.grid());
  const organ = await page.evaluate(() => window.__ap.meshes.find((m) => m.name === "vertebrae_L1") ?? window.__ap.meshes[0]);
  await page.evaluate((w) => window.__ap.growAt(w), organ.centroid_lps);
  await expect.poll(() => page.evaluate(() => window.__ap.draft.voxels)).toBeGreaterThan(0);
  await page.getByRole("button", { name: "Interpolate" }).click();
  await expect.poll(() => page.evaluate(() => window.__ap.busy), { timeout: 120_000 }).toBe(false);
  await expect.poll(() => page.evaluate(() => {
    const liveVoxels = window.__ap.draftProfile()[0].reduce((sum, [, count]) => sum + count, 0);
    return window.__ap.draft.voxels === liveVoxels;
  })).toBe(true);
  const voxels = await page.evaluate(() => window.__ap.draft.voxels);
  const pending = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download annotation" }).click();
  const download = await pending;
  expect(download.suggestedFilename()).toBe(`${CASE}-region.nii.gz`);
  const buffer = Uint8Array.from(gunzipSync(readFileSync((await download.path())!))).buffer;
  const header = readHeader(buffer)!;
  expect(header.dims.slice(1, 4)).toEqual(grid.dims);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 4; col++) expect(header.affine[row][col]).toBeCloseTo(grid.affine[row * 4 + col] * (row < 2 ? -1 : 1), 3);
  }
  expect(new Uint8Array(readImage(header, buffer)).reduce((a, b) => a + b, 0)).toBe(voxels);
  expect(writes).toEqual([]);
  await page.getByRole("button", { name: "Help", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Viewer help" })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath("viewer-notes.png") });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole("button", { name: "Close help" })).toBeInViewport();
  await page.screenshot({ path: testInfo.outputPath("viewer-notes-mobile.png") });
  await page.getByRole("button", { name: "Close help" }).click();
  await expect(page.getByRole("dialog", { name: "Viewer help" })).toHaveCount(0);
});
