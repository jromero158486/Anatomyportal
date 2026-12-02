import { defineConfig } from "@playwright/test";

// Static demo (`npm run build:static` + `anatomy-portal export-static`) served as plain files, no API.
const port = Number(process.env.AP_STATIC_PORT ?? 8792);
const base = process.env.AP_BASE ?? "/anatomy-portal/";

export default defineConfig({
  testDir: "e2e-static",
  timeout: 180_000,
  expect: { timeout: 30_000 },
  workers: 1,
  reporter: [["list"]],
  use: {
    channel: process.env.AP_BROWSER_CHANNEL,
    baseURL: `http://127.0.0.1:${port}${base}`,
    viewport: { width: 1400, height: 900 },
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] },
  },
  webServer: {
    command: `uv run --no-sync python e2e/serve.py --static --port ${port}`,
    url: `http://127.0.0.1:${port}${base}api/cases.json`,
    timeout: 300_000,
    reuseExistingServer: false,
  },
});
