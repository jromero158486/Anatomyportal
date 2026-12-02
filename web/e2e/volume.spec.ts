import { mkdirSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

type P3 = [number, number, number];
type Ap = {
  status: string;
  backend: string | null;
  meshes: { id: number; centroid_lps: P3 }[];
  toClient3d(w: P3): [number, number];
  volume: { engine: string; ms: number } | null;
  volCoverage(): Promise<number> | null;
  volNdc(w: P3): [number, number] | null;
};
declare const window: Window & { __ap: Ap };

const SHOTS = process.env.AP_SHOTS ?? "../var/shots";
// SwiftShader WebGPU on a GPU-less VM: checks the ray marcher is correct, not how fast it is.
test.use({
  launchOptions: {
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu", "--enable-features=Vulkan"],
  },
});

async function open(page: Page, query = "") {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(`/?case=phantom${query}`);
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  return errors;
}

/** The ray marcher's world→clip matrix must project a point where vtk.js draws it. */
async function expectSameProjection(page: Page) {
  const box = (await page.getByTestId("view-3d").boundingBox())!;
  for (const m of (await page.evaluate(() => window.__ap.meshes)).slice(0, 3)) {
    const [ndc, px] = await page.evaluate((w) => [window.__ap.volNdc(w)!, window.__ap.toClient3d(w)], m.centroid_lps);
    expect(Math.abs(box.x + ((ndc[0] + 1) / 2) * box.width - px[0])).toBeLessThan(1.5);
    expect(Math.abs(box.y + ((1 - ndc[1]) / 2) * box.height - px[1])).toBeLessThan(1.5);
  }
}

test("volume rendering: WGSL ray marching, presets, camera and toggle", async ({ page }) => {
  const errors = await open(page);
  const backend = await page.evaluate(() => window.__ap.backend);
  const engine = backend === "webgpu" ? "WGSL" : "vtk.js";
  await page.getByRole("button", { name: "Volume" }).click();
  await expect(page.getByTestId("volume-engine")).toContainText(new RegExp(`${engine} \\d+ ms`), { timeout: 30_000 });
  await expect(page.getByTestId("volume")).toBeVisible({ visible: backend === "webgpu" });
  await expectSameProjection(page);
  const abdomen = (await page.evaluate(() => window.__ap.volCoverage()))!;
  expect(abdomen).toBeGreaterThan(0.05);
  expect(abdomen).toBeLessThan(0.95);
  mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: `${SHOTS}/volume.png` });
  await page.keyboard.press("2");
  await expect.poll(() => page.evaluate(() => window.__ap.volCoverage()!)).toBeLessThan(abdomen);
  const box = (await page.getByTestId("view-3d").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 80, box.y + box.height / 2 + 30, { steps: 5 });
  await page.mouse.up();
  await expectSameProjection(page);
  await page.keyboard.press("w");
  await expect(page.getByTestId("volume-engine")).toHaveCount(0);
  await expect(page.getByTestId("volume")).toBeHidden();
  expect(errors).toEqual([]);
});

test("volume rendering falls back to vtk.js (WebGL2)", async ({ page }) => {
  const errors = await open(page, "&vol=vtk.js");
  await page.keyboard.press("w");
  await expect(page.getByTestId("volume-engine")).toContainText(/vtk\.js \d+ ms/, { timeout: 30_000 });
  await expect(page.getByTestId("volume")).toBeHidden();
  expect((await page.evaluate(() => window.__ap.volCoverage()))!).toBeGreaterThan(0.05);
  expect(errors).toEqual([]);
});
