import { expect, test, type Page } from "@playwright/test";

type P3 = [number, number, number];
type Mesh = { id: number; name: string; centroid_lps: P3 };
type Ap = {
  status: string;
  selected: number;
  backend: string;
  meshes: Mesh[];
  center(): P3;
  labelAt(w: P3): number;
  voi(v: string): { lower: number; upper: number };
  modality: string;
  caseId: string;
  toClient3d(w: P3): [number, number];
};
declare const window: Window & { __ap: Ap };

const CASE = process.env.AP_CASE ?? "phantom";
const SHOTS = process.env.AP_SHOTS ?? "../var/shots";

async function open(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(`/?case=${CASE}`);
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  await page.waitForTimeout(500);
  return errors;
}

async function liver(page: Page): Promise<Mesh> {
  const meshes = await page.evaluate(() => window.__ap.meshes);
  return meshes.find((m) => m.name === "liver")!;
}

test("three MPR views, 3D meshes, badge and viewer title", async ({ page }) => {
  const errors = await open(page);
  for (const v of ["axial", "coronal", "sagittal", "3d"]) {
    await expect(page.getByTestId(`view-${v}`).locator("canvas").first()).toBeVisible();
  }
  await expect(page.getByTestId("backend")).toHaveText(/WebGL2|WebGPU/);
  await expect(page.getByRole("heading", { name: "Anatomy Portal", exact: true })).toBeVisible();
  const shot = await page.getByTestId("view-axial").screenshot();
  expect(shot.length).toBeGreaterThan(20_000);
  await page.screenshot({ path: `${SHOTS}/m1-${CASE}-overview.png` });
  expect(errors).toEqual([]);
});

test("window/level presets and right-drag", async ({ page }) => {
  await open(page);
  // toLowHighRange follows the DICOM linear VOI formula: upper - lower = width - 1.
  const width = (r: { lower: number; upper: number }) => Math.round(r.upper - r.lower) + 1;
  expect(width(await page.evaluate(() => window.__ap.voi("axial")))).toBe(400);
  await page.getByLabel("Window bone").click();
  for (const v of ["axial", "coronal", "sagittal"]) {
    expect(width(await page.evaluate((id) => window.__ap.voi(id), v))).toBe(1800);
  }
  await page.keyboard.press("3");
  expect(width(await page.evaluate(() => window.__ap.voi("coronal")))).toBe(1500);
  const before = await page.evaluate(() => window.__ap.voi("axial"));
  const box = (await page.getByTestId("view-axial").boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.7, box.y + box.height * 0.7);
  await page.mouse.down({ button: "right" });
  await page.mouse.move(box.x + box.width * 0.85, box.y + box.height * 0.6, { steps: 8 });
  await page.mouse.up({ button: "right" });
  const after = await page.evaluate(() => window.__ap.voi("axial"));
  expect(after).not.toEqual(before);
});

test("clicking an organ in 3D selects it and moves all slices to its centroid", async ({ page }) => {
  await open(page);
  const target = await liver(page);
  const [x, y] = await page.evaluate((c) => window.__ap.toClient3d(c), target.centroid_lps);
  await page.mouse.click(x, y);
  await expect.poll(() => page.evaluate(() => window.__ap.selected)).toBe(target.id);
  const offset = async () => {
    const c = await page.evaluate(() => window.__ap.center());
    return Math.max(...c.map((v, i) => Math.abs(v - target.centroid_lps[i])));
  };
  await expect.poll(offset).toBeLessThan(2);
  const center = await page.evaluate(() => window.__ap.center());
  // Mesh (LPS) and slice labelmap agree at that world point.
  expect(await page.evaluate((c) => window.__ap.labelAt(c), center)).toBe(target.id);
  await expect(page.getByTestId("readout")).toContainText("liver");
  await page.screenshot({ path: `${SHOTS}/m1-${CASE}-liver.png` });
  await page.keyboard.press("Escape");
  await expect.poll(() => page.evaluate(() => window.__ap.selected)).toBe(0);
});

test("clicking a slice moves the crosshair and selects the structure under it", async ({ page }) => {
  await open(page);
  const box = (await page.getByTestId("view-axial").boundingBox())!;
  const before = await page.evaluate(() => window.__ap.center());
  await page.mouse.click(box.x + box.width * 0.42, box.y + box.height * 0.45);
  await expect.poll(() => page.evaluate(() => window.__ap.center())).not.toEqual(before);
  const center = await page.evaluate(() => window.__ap.center());
  const label = await page.evaluate((c) => window.__ap.labelAt(c), center);
  await expect.poll(() => page.evaluate(() => window.__ap.selected)).toBe(label);
});

test("organ dots and licence dialog", async ({ page }) => {
  await open(page);
  const dots = page.getByTestId("organs").locator("button");
  expect(await dots.count()).toBeGreaterThanOrEqual(5);
  await page.getByLabel("spleen", { exact: true }).click();
  await expect(page.getByTestId("readout")).toContainText("spleen");
  await page.getByLabel("About").click();
  const { attribution } = await (await page.request.get(`/api/cases/${CASE}`)).json();
  await expect(page.getByRole("dialog")).toContainText(CASE === "phantom" ? "Synthetic phantom" : attribution.licence);
  await expect(page.getByRole("dialog")).toContainText("not intended for clinical diagnosis");
});

test("find-the-organ quiz scores hits and misses", async ({ page }) => {
  const errors = await open(page);
  await page.keyboard.press("q");
  const quiz = page.getByTestId("quiz");
  await expect(quiz).toContainText("0/0");
  const target = Number(await quiz.getAttribute("data-target"));
  await page.evaluate((id) => (window.__ap as unknown as { select(i: number): void }).select(id), target);
  await expect(quiz).toContainText("1/1 ✓");
  const next = Number(await quiz.getAttribute("data-target"));
  const meshes = await page.evaluate(() => window.__ap.meshes);
  const wrong = meshes.find((m) => m.id !== next && m.id !== target)!.id;
  await page.evaluate((id) => (window.__ap as unknown as { select(i: number): void }).select(id), wrong);
  await expect(quiz).toContainText("1/2 ✗");
  await page.keyboard.press("q");
  await expect(quiz).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("cryosection overlay sits on the axial CT and steps between photos", async ({ page, request }) => {
  await open(page);
  const id = CASE;
  const d = await (await request.get(`/api/cases/${id}`)).json();
  test.skip(!d.cryo?.slices?.length, "case has no cryosections");
  await page.keyboard.press("c");
  const img = page.getByTestId("cryo");
  await expect(img).toBeVisible();
  const first = await img.getAttribute("data-name");
  const box = (await img.boundingBox())!;
  const view = (await page.getByTestId("view-axial").boundingBox())!;
  expect(box.width).toBeGreaterThan(view.width * 0.3);
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  expect(cx > view.x && cx < view.x + view.width && cy > view.y && cy < view.y + view.height).toBe(true);
  await page.screenshot({ path: `${SHOTS}/cryo-${id}.png` });
  await page.getByLabel("Next cryosection").click();
  await expect.poll(() => img.getAttribute("data-name")).not.toBe(first);
  await page.getByLabel("Cryosection opacity").fill("0.3");
  await expect(img).toHaveCSS("opacity", "0.3");
  await page.getByLabel("Cryosection", { exact: true }).click();
  await expect(img).toHaveCount(0);
});

test("CT/MR switch loads an MR case with its percentile window and back", async ({ page, request }) => {
  const cases: { id: string; modality: string; subject?: string | null }[] = await (await request.get("/api/cases")).json();
  await open(page);
  const start = await page.evaluate(() => window.__ap.caseId);
  const subject = cases.find((c) => c.id === start)?.subject;
  const mr = cases.find((c) => c.modality === "MRI" && (!subject || c.subject === subject));
  test.skip(!mr || !cases.some((c) => c.modality === "CT"), "needs a CT and an MR case");
  const ct = await page.evaluate(() => window.__ap.voi("axial"));
  const at = await page.evaluate(() => window.__ap.center());
  await page.getByLabel("Modality MRI").click();
  await expect.poll(() => page.evaluate(() => window.__ap.modality)).toBe("MRI");
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 120_000 });
  expect(await page.evaluate(() => window.__ap.caseId)).toBe(mr!.id);
  // Same patient on the same grid: the crosshair stays on the same world point.
  if (subject) await expect.poll(() => page.evaluate(() => window.__ap.center())).toEqual(at);
  const { display_window: win } = await (await request.get(`/api/cases/${mr!.id}`)).json();
  await expect.poll(() => page.evaluate(() => window.__ap.voi("axial"))).toEqual({ lower: win[0], upper: win[1] });
  await expect(page.getByLabel("Window bone")).toHaveCount(0);
  await expect(page.getByLabel("Window auto")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/mr-${mr!.id}-overview.png` });
  await page.getByLabel("Modality CT").click();
  await expect.poll(() => page.evaluate(() => window.__ap.modality)).toBe("CT");
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 120_000 });
  await expect.poll(() => page.evaluate(() => window.__ap.voi("axial"))).toEqual(ct);
});
