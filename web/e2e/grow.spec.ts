import { expect, test } from "@playwright/test";

type P3 = [number, number, number];
type Grow = { voxels: number; lo: number; hi: number; capped: boolean };
type Ap = {
  status: string;
  draft: { voxels: number; dice: number | null; ref: number };
  meshes: { id: number; name: string; centroid_lps: P3 }[];
  jumpTo(w: P3): void;
  select(id: number): void;
  clientAt(view: string, w: P3): [number, number];
  undo(): void;
  growAt(w: P3, subtract?: boolean): Grow | null;
};
declare const window: Window & { __ap: Ap };

test("one click grows an organ into the draft; shift-click removes it; undo restores", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/?case=phantom");
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  const meshes = await page.evaluate(() => window.__ap.meshes);
  // High-contrast structure (700 HU in 40 HU tissue): the grown region should match the mask.
  const organ = meshes.find((m) => m.name === "vertebrae_L1")!;
  await page.evaluate((id) => window.__ap.select(id), organ.id);
  await page.evaluate((w) => window.__ap.jumpTo(w), organ.centroid_lps);
  await page.waitForTimeout(300);
  await page.getByRole("button", { name: "Grow" }).click();
  const [x, y] = await page.evaluate((w) => window.__ap.clientAt("axial", w), organ.centroid_lps);
  await page.mouse.click(x, y);
  await expect.poll(() => page.evaluate(() => window.__ap.draft.voxels)).toBeGreaterThan(0);
  await expect(page.getByTestId("grow-info")).toContainText("…");
  const d = await page.evaluate(() => window.__ap.draft);
  expect(d.ref).toBe(organ.id);
  expect(d.dice!).toBeGreaterThan(0.9);
  await page.keyboard.down("Shift");
  await page.mouse.click(x, y);
  await page.keyboard.up("Shift");
  await expect.poll(() => page.evaluate(() => window.__ap.draft.voxels)).toBe(0);
  await page.evaluate(() => window.__ap.undo());
  await expect.poll(() => page.evaluate(() => window.__ap.draft.voxels)).toBe(d.voxels);
  // Low contrast (phantom liver 60 HU next to 40 HU body): growing leaks and stops at the cap.
  const liver = meshes.find((m) => m.name === "liver")!;
  const leak = (await page.evaluate((w) => window.__ap.growAt(w), liver.centroid_lps))!;
  expect(leak.capped).toBe(true);
  await expect(page.getByTestId("grow-info")).toContainText("capped at 60 mm");
  const outside = await page.evaluate((w) => window.__ap.growAt([w[0], w[1], w[2] + 5000]), liver.centroid_lps);
  expect(outside!.voxels).toBe(0);
  expect(errors).toEqual([]);
});
