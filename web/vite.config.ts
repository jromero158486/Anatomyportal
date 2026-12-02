/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { createReadStream, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const api = process.env.API_URL ?? "http://127.0.0.1:8765";

// ITK-Wasm pipelines (labelmap interpolation) default to a CDN; ship and load them from the app itself.
const ITK_DIR = fileURLToPath(
  new URL("node_modules/@itk-wasm/morphological-contour-interpolation/dist/pipelines", import.meta.url),
);
const ITK_URL = "/itk/pipelines";
function itkLocal(emit: boolean): Plugin {
  let base = "/";
  return {
    name: "itk-pipelines-local",
    configResolved(c) {
      base = c.base;
    },
    transform(code, id) {
      if (!id.includes("morphological-contour-interpolation/dist/pipelines-base-url")) return;
      const out = code.replace(/`https:\/\/cdn\.jsdelivr\.net[^`]*`/, `new URL("${base.replace(/\/$/, "")}${ITK_URL}", self.location.href).href`);
      if (out === code) throw new Error("itk-pipelines-local: CDN default not found; check @itk-wasm version");
      return out;
    },
    configureServer(server) {
      server.middlewares.use(ITK_URL, (req, res, next) => {
        const name = (req.url ?? "").replace(/^\//, "").split("?")[0];
        if (!readdirSync(ITK_DIR).includes(name)) return next();
        res.setHeader("Content-Type", name.endsWith(".js") ? "text/javascript" : "application/wasm");
        createReadStream(join(ITK_DIR, name)).pipe(res);
      });
    },
    generateBundle() {
      if (!emit) return;
      for (const f of readdirSync(ITK_DIR)) {
        this.emitFile({ type: "asset", fileName: `itk/pipelines/${f}`, source: readFileSync(join(ITK_DIR, f)) });
      }
    },
  };
}

export default defineConfig(({ mode }) => ({
  define: { "import.meta.env.VITE_STATIC": JSON.stringify(mode === "static" ? "1" : process.env.VITE_STATIC ?? "0") },
  plugins: [react(), itkLocal(true)],
  resolve: {
    // Cornerstone's Mesh cache pulls vtk.js XMLReader -> xmlbuilder2, whose Node entry breaks in browsers.
    alias: {
      xmlbuilder2: fileURLToPath(new URL("node_modules/xmlbuilder2/lib/xmlbuilder2.min.js", import.meta.url)),
    },
  },
  server: { proxy: { "/api": api } },
  preview: { proxy: { "/api": api } },
  worker: { format: "es", plugins: () => [itkLocal(false)] },
  optimizeDeps: { exclude: ["@cornerstonejs/dicom-image-loader", "@itk-wasm/morphological-contour-interpolation"] },
  test: { include: ["src/**/*.test.ts"] },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 5000,
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL("index.html", import.meta.url)),
        bench: fileURLToPath(new URL("bench.html", import.meta.url)),
      },
    },
  },
}));
