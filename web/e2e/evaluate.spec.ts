import { expect, test } from "@playwright/test";

const CASE = process.env.AP_CASE ?? "phantom";

type Row = { organ: string; method: string; k: number | null; dice: number };
type Run = { name: string; metric_kind: string; rows: Row[] };

test("evaluation panel plots stored Dice vs k for the selected organ", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`/?case=${CASE}`);
  await expect.poll(() => page.evaluate(() => window.__ap?.status), { timeout: 120_000 }).toBe("ready");
  const d = await (await page.request.get(`/api/cases/${CASE}`)).json();
  const runs: Run[] = d.evaluations ?? [];
  test.skip(!runs.length, "case has no stored evaluation");
  const run = runs[runs.length - 1];
  const organ = run.rows[0].organ;
  const label = d.labels.find((l: { name: string }) => l.name === organ);
  await page.evaluate((id) => (window.__ap!.select as (n: number) => void)(id), label.id);

  await page.keyboard.press("v");
  const panel = page.getByTestId("evaluation");
  await expect(panel).toContainText(run.metric_kind);
  if (CASE === "phantom") await expect(panel).toContainText("agreement");
  if (CASE.startsWith("amos_")) await expect(panel).toContainText("accuracy");
  const rows = run.rows.filter((r) => r.organ === organ);
  for (const r of rows) {
    const el = r.k === null ? panel.locator(`line[data-method="${r.method}"]`) : panel.locator(`g[data-method="${r.method}"] circle[data-k="${r.k}"]`);
    await expect(el).toHaveAttribute("data-dice", String(r.dice));
  }
  await page.screenshot({ path: `../var/shots/m4-${CASE}-${organ}-evaluation.png` });
  await page.getByRole("button", { name: "Evaluation" }).click();
  await expect(panel).toHaveCount(0);
  expect(errors).toEqual([]);
});
