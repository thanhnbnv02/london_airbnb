import { defineConfig } from "vitest/config";

// The API has no CORS headers, so in development the browser calls /api on this origin and
// Vite forwards it to the local API (`make run-api`), as nginx does in the image.
const apiProxy = {
  "/api": {
    target: "http://localhost:8000",
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api\/health$/, "/").replace(/^\/api/, ""),
  },
};

export default defineConfig({
  server: { proxy: apiProxy },
  preview: { proxy: apiProxy },
  test: { environment: "happy-dom" },
});
