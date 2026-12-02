import { expect, test, type Request } from "@playwright/test";

type Grid = { dims: number[]; affine: number[] };
type Ap = {
  status: string;
  caseId: string;
  grid(): Grid;
  imageSum(): number;
  local: { dims: number[]; axcodes: string; geometry: string } | null;
  meshes?: { name: string; centroid_lps: [number, number, number] }[];
  draft: { voxels: number };
  growAt(w: [number, number, number]): { voxels: number } | null;
  setVolume(on: boolean): void;
};
declare const window: Window & { __ap: Ap };

test("a dropped .nii.gz opens locally with the same geometry and voxels, without any upload", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/?case=phantom");
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  const ref = await page.evaluate(() => ({
    grid: window.__ap.grid(),
    sum: window.__ap.imageSum(),
    seed: window.__ap.meshes!.find((m) => m.name === "vertebrae_L1")!.centroid_lps,
  }));

  const sent: Request[] = [];
  page.on("request", (r) => sent.push(r));
  await page.evaluate(async () => {
    const d = await (await fetch("/api/cases/phantom")).json();
    const bytes = await (await fetch(d.files["ct.nii.gz"])).arrayBuffer();
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], "my_scan.nii.gz"));
    document.body.dispatchEvent(new DragEvent("dragover", { dataTransfer: dt, bubbles: true, cancelable: true }));
    document.body.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
  });
  const after = sent.length;
  // `status` can still read "ready" from the previous case for one render, so also wait for the new grid.
  await page.waitForFunction(
    () => {
      try {
        return window.__ap.caseId.startsWith("local:") && window.__ap.status === "ready" && window.__ap.grid().dims.length === 3;
      } catch {
        return false;
      }
    },
    null,
    { timeout: 150_000 },
  );
  await expect(page.getByTestId("local-info")).toContainText("my_scan.nii.gz");
  await expect(page.getByTestId("local-info")).toContainText("local only");
  const got = await page.evaluate(() => ({ grid: window.__ap.grid(), sum: window.__ap.imageSum(), info: window.__ap.local }));
  expect(got.grid.dims).toEqual(ref.grid.dims);
  got.grid.affine.forEach((v, i) => expect(v).toBeCloseTo(ref.grid.affine[i], 4));
  expect(got.sum).toBe(ref.sum);
  expect(got.info!.geometry).not.toBe("none");
  await expect(page.getByRole("button", { name: "Save" })).toHaveCount(0);
  const later = sent.slice(after);
  expect(later.filter((r) => r.method() !== "GET")).toEqual([]);
  expect(later.map((r) => r.url()).filter((u) => u.includes("/api/"))).toEqual([]);
  const g = await page.evaluate((w) => window.__ap.growAt(w), ref.seed);
  expect(g!.voxels).toBeGreaterThan(0);
  await expect.poll(() => page.evaluate(() => window.__ap.draft.voxels)).toBe(g!.voxels);
  await page.evaluate(() => window.__ap.setVolume(true));
  await expect(page.getByTestId("volume-engine")).toContainText(/(WGSL|vtk\.js) \d+ ms/, { timeout: 30_000 });
  expect(sent.slice(after).filter((r) => r.method() !== "GET")).toEqual([]);
  expect(errors).toEqual([]);
});

test("a file that is not a NIfTI volume is refused and the open case stays", async ({ page }) => {
  await page.goto("/?case=phantom");
  await page.waitForFunction(() => window.__ap?.status === "ready", null, { timeout: 150_000 });
  await page.getByTestId("open-file").setInputFiles({ name: "notes.nii", mimeType: "application/octet-stream", buffer: Buffer.alloc(600, 7) });
  await expect(page.getByTestId("local-error")).toContainText("not a NIfTI");
  expect(await page.evaluate(() => window.__ap.caseId)).toBe("phantom");
  expect(await page.evaluate(() => window.__ap.status)).toBe("ready");
});
