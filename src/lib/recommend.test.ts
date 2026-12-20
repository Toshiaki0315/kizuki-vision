import { describe, expect, it } from "vitest";
import type { CompareRow } from "./compare";
import { recommend } from "./recommend";
import { wilson } from "./summary";

const row = (method: string, correct: number, n: number, inferMs: number, imageAuroc: number | null = 0.9): CompareRow => ({
  method,
  autoThreshold: 0.5,
  imageAuroc,
  pixelAuroc: null,
  accuracy: n === 0 ? null : correct / n,
  recall: null,
  fpr: null,
  meanIou: null,
  fitMs: 100,
  inferMs,
  ci: { accuracy: wilson(correct, n), recall: null, fpr: null },
});

describe("recommend", () => {
  it("takes the most accurate method when it is clearly better", () => {
    const r = recommend([row("a", 190, 200, 5), row("b", 120, 200, 1), row("c", 100, 200, 0.5)]);
    expect(r).toEqual({ method: "a", contenders: ["a"], mostAccurate: "a", speedup: 1 });
  });

  it("takes the fastest of the methods the test images cannot tell apart", () => {
    const r = recommend([row("slow", 185, 200, 6), row("fast", 180, 200, 2), row("weak", 100, 200, 0.1)]);
    expect(r).toMatchObject({ method: "fast", contenders: ["slow", "fast"], mostAccurate: "slow" });
    expect(r!.speedup).toBeCloseTo(3);
  });

  it("breaks a speed tie by image AUROC, then accuracy", () => {
    expect(recommend([row("a", 9, 10, 1, 0.8), row("b", 8, 10, 1, 0.95)])!.method).toBe("b");
    expect(recommend([row("a", 8, 10, 1), row("b", 9, 10, 1)])!.method).toBe("b");
  });

  it("needs two methods with labelled test images", () => {
    expect(recommend([row("a", 9, 10, 1)])).toBeNull();
    expect(recommend([row("a", 0, 0, 1), row("b", 0, 0, 1)])).toBeNull();
  });
});
