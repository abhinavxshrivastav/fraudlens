// `defineConfig` comes from vitest/config rather than vite so the `test`
// block is typed. Importing it from "vite" leaves `test` unknown.
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath, URL } from "node:url";

// The console talks to the FastAPI service. In development Vite proxies both
// REST and WebSocket traffic so the browser sees a single origin and no CORS
// preflight is involved; in production the API serves the built assets itself,
// so the same relative paths work unchanged.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  // The `@/` alias is declared in tsconfig for the type checker, but the
  // bundler resolves imports independently and needs its own copy. Without
  // this, `tsc --noEmit` passes and `vite build` fails.
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  server: {
    port: 5173,
    proxy: {
      // No rewrite: the API is namespaced under /api on the server too, so the
      // prefix must survive the proxy.
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/ws": {
        target: "ws://localhost:8000",
        ws: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: true,
    rollupOptions: {
      output: {
        // Split the two large, rarely-changing dependencies into their own
        // chunks. They then cache independently of application code, so a
        // deploy that only touches a component does not force every visitor to
        // re-download ~500 kB. Recharts is by far the biggest single dependency
        // and is only needed on the chart pages.
        manualChunks: {
          react: ["react", "react-dom", "react-router-dom"],
          charts: ["recharts"],
        },
      },
    },
    chunkSizeWarningLimit: 600,
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test-setup.ts"],
  },
});
