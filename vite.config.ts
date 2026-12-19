import { defineConfig } from "vite";

// Tauri expects a fixed dev server port and serves the built files from dist/.
export default defineConfig({
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    watch: { ignored: ["**/src-tauri/**"] },
  },
  build: {
    outDir: "dist",
    target: "safari16",
  },
});
