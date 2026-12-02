import { expect, test, type Page } from "@playwright/test";

const CASE = process.env.AP_CASE ?? "phantom";
const SHOTS = "../var/shots";

type Row = {
  id: number;
  name: string;
  status: string;
  dice: number;
  prediction_ml: number;
  fp_voxels: number;
  fn_voxels: number;
};
type Pred = { id: string; agreement: { structures: Row[] } };

async function open(page: Page, errors: string[]): Promise<Pred[]> {
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`/?case=${CASE}`);
  await expect.poll(() => page.evaluate(() => window.__ap?.status), { timeout: 120_000 }).toBe("ready");
  const d = await (await page.request.get(`/api/cases/${CASE}`)).json();
  return d.predictions ?? [];
}

const ap = <T>(page: Page, key: string) => page.evaluate((k) => window.__ap![k], key) as Promise<T>;

test("model layer, agreement card, error map and predicted surface", async ({ page }) => {
  const errors: string[] = [];
  const preds = await open(page, errors);
  test.skip(!preds.length, "case has no stored predictions");
  const card = page.getByTestId("agreement");
  let errorsOn = false;
  // Every stored model: browser voxel-wise error map must agree with the server metrics on the same grid.
  for (const pred of preds) {
    const liver = pred.agreement.structures.find((r) => r.name === "liver")!;
    await page.evaluate((id) => (window.__ap!.select as (n: number) => void)(id), liver.id);
    await page.getByRole("button", { name: `Layer ${pred.id}`, exact: true }).click();
    await expect.poll(() => ap(page, "layer")).toBe(pred.id);
    await expect(card).toContainText(`Dice ${liver.dice.toFixed(2)}`);
    if (liver.prediction_ml > 0)
      await expect.poll(() => page.evaluate(() => (window.__ap!.predictionTriangles as () => number)())).toBeGreaterThan(0);
    if (!errorsOn) {
      await page.getByRole("button", { name: "Error map" }).click();
      errorsOn = true;
    }
    await expect
      .poll(() => ap<{ fp: number; fn: number } | null>(page, "errStats"))
      .toEqual({ fp: liver.fp_voxels, fn: liver.fn_voxels, tp: expect.any(Number) });
    await expect(card).toContainText(String(liver.fp_voxels));
    await page.screenshot({ path: `${SHOTS}/m3-${CASE}-${pred.id}-liver-errors.png` });
  }

  const withMissed = preds.find((p) => p.agreement.structures.some((r) => r.status === "missed"));
  if (withMissed) {
    const missed = withMissed.agreement.structures.find((r) => r.status === "missed")!;
    await page.getByRole("button", { name: `Layer ${withMissed.id}`, exact: true }).click();
    await page.evaluate((id) => (window.__ap!.select as (n: number) => void)(id), missed.id);
    await expect(card).toContainText("missed");
    await expect.poll(() => ap<{ fp: number; fn: number } | null>(page, "errStats")).toMatchObject({ fp: 0, fn: missed.fn_voxels });
    expect(await page.getByRole("button", { name: missed.name.replace(/_/g, " ") }).getAttribute("data-dice")).toBe("0");
  }

  const last = preds[preds.length - 1];
  await page.getByRole("button", { name: `Layer ${last.id}`, exact: true }).click();
  await page.keyboard.press("l");
  await expect.poll(() => ap(page, "layer")).toBe("reference");
  await expect.poll(() => ap(page, "errStats")).toBeNull();
  await expect.poll(() => page.evaluate(() => (window.__ap!.predictionTriangles as () => number)())).toBe(0);
  await expect(card).toHaveCount(0);
  expect(errors).toEqual([]);
});
