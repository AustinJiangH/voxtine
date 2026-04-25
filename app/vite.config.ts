import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri-friendly Vite config:
//   * Fixed port 1420 for the dev server (matches what tauri.conf.json
//     would expect when devUrl is set; left here for `npm run dev`
//     standalone testing too).
//   * `clearScreen: false` so Tauri's compile output isn't clobbered.
//   * Build output to `app/dist/` — matches `frontendDist` in
//     tauri.conf.json.
export default defineConfig({
  plugins: [react()],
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
