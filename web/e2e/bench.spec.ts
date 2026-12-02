import { mkdirSync, writeFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import type { BenchResult } from "../src/bench";

const SHOTS = process.env.AP_SHOTS ?? "../var/shots";
// WebGPU needs a secure context (http://127.0.0.1 is one); on a machine without a GPU Chromium
// falls back to SwiftShader, so this checks correctness, not GPU speed.
test.use({
  launchOptions: {
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu", "--enable-features=Vulkan"],
  },
});

test("available marching-cubes engines give the CPU mesh", async ({ page }, testInfo) => {
  const sizes = process.env.AP_BENCH_SIZES ?? "48,96";
  const reps = process.env.AP_BENCH_REPS ?? "2";
  await page.goto(`/bench.html?sizes=${sizes}&reps=${reps}`);
  await page.waitForFunction(() => window.__bench?.done, null, { timeout: 170_000 });
  const r = (await page.evaluate(() => window.__bench)) as BenchResult;
  expect(r.error).toBeUndefined();
  mkdirSync(SHOTS, { recursive: true });
  writeFileSync(`${SHOTS}/bench.json`, JSON.stringify(r, null, 2));
  await page.screenshot({ path: `${SHOTS}/bench.png`, fullPage: true });
  const methods = new Set(r.rows.map((x) => x.method));
  expect([...methods]).toEqual(expect.arrayContaining(["cpu-vtk.js", "cpu-js", "webgl2"]));
  if (r.adapter || process.env.AP_REQUIRE_WEBGPU === "1") {
    expect(methods.has("webgpu"), "WebGPU adapter must produce benchmark results").toBe(true);
  } else {
    testInfo.annotations.push({ type: "capability", description: "WebGPU unavailable; CPU and WebGL2 paths verified." });
  }
  for (const n of new Set(r.rows.map((x) => x.n))) {
    const rows = r.rows.filter((x) => x.n === n);
    const ref = rows.find((x) => x.method === "cpu-vtk.js")!;
    for (const x of rows) {
      expect(x.tris, `${x.method} ${n}`).toBe(ref.tris);
      expect(Math.abs(x.volume - ref.volume) / ref.volume, `${x.method} ${n}`).toBeLessThan(1e-4);
    }
  }
});
