import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Tauri-friendly Vite config:
//   * Tailwind v4 via the official Vite plugin — no PostCSS config,
//     no `tailwind.config.js`. Theme + custom utilities live in CSS
//     (see `src/index.css`).
//   * Fixed port 1420 for the dev server.
//   * `clearScreen: false` so Tauri's compile output isn't clobbered.
//   * Build output to `app/dist/` — matches `frontendDist` in
//     tauri.conf.json.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "esnext",
  },
});
