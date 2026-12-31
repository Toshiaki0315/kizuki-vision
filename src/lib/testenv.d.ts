// Values vite.config.ts hands to the tests through `inject`.
/// <reference types="vite/client" />
import "vitest";

declare module "vitest" {
  export interface ProvidedContext {
    /** True under `npm run coverage`, where instrumentation slows the code down. */
    coverage: boolean;
  }
}
