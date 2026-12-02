import { defineConfig } from "@playwright/test";

// AP_DATA selects processed real cases; otherwise serve.py prepares synthetic fixtures.
const port = Number(process.env.AP_PORT ?? 8791);

export default defineConfig({
  testDir: "e2e",
  timeout: 180_000,
  expect: { timeout: 30_000 },
  workers: 1,
  reporter: [["list"]],
  use: {
    channel: process.env.AP_BROWSER_CHANNEL,
    baseURL: `http://127.0.0.1:${port}`,
    viewport: { width: 1400, height: 900 },
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] },
  },
  webServer: {
    command: `uv run --no-sync python e2e/serve.py --port ${port}`,
    url: `http://127.0.0.1:${port}/api/cases`,
    timeout: 240_000,
    reuseExistingServer: false,
  },
});
