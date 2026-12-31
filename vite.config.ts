/// <reference types="vitest/config" />
import { defineConfig } from "vite";

// `npm run coverage` sets this: instrumented code runs several times slower,
// so timing tests loosen their limits (see src/lib/testenv.d.ts).
const coverage = process.env.KIZUKI_COVERAGE === "1";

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
  test: {
    provide: { coverage },
    // Hand the real style sheet to the tests that check it (it is empty otherwise).
    css: { include: [/styles\.css/] },
    coverage: {
      provider: "v8",
      include: ["src/**/*.ts"],
      // main.ts only wires the Tauri bridge into the window; it runs in the app, not in tests.
      exclude: ["src/**/*.test.ts", "src/**/*.d.ts", "src/main.ts"],
      reporter: ["text", "html"],
      thresholds: { statements: 90, branches: 90, functions: 90, lines: 90 },
    },
  },
});
