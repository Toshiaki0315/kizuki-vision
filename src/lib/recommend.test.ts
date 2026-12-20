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
    expect(r).toEqual({ method: "a", contenders: ["a"], mostAccurate: "a", speedup: 1, reason: "clear" });
  });

  it("takes the fastest of the methods the test images cannot tell apart, when clearly faster", () => {
    const r = recommend([row("slow", 185, 200, 6), row("fast", 180, 200, 2), row("weak", 100, 200, 0.1)]);
    expect(r).toMatchObject({ method: "fast", contenders: ["slow", "fast"], mostAccurate: "slow", reason: "faster" });
    expect(r!.speedup).toBeCloseTo(3);
  });

  it("keeps the most accurate when the tied ones are only a little faster", () => {
    // 4.1 vs 3.5 ms: not worth 87% -> 82%.
    const r = recommend([row("best", 174, 200, 4.1), row("quick", 164, 200, 3.5)]);
    expect(r).toMatchObject({ method: "best", mostAccurate: "best", speedup: 1, reason: "accurate" });
    expect(recommend([row("best", 174, 200, 6), row("quick", 164, 200, 4)])!.method).toBe("quick"); // exactly 1.5x
  });

  it("does not trade more than 5 points of accuracy for speed, however wide the intervals", () => {
    // 10 test images: 9/10 and 6/10 cannot be told apart, but 30 points is no trade.
    const r = recommend([row("cnn", 9, 10, 9), row("tiny", 6, 10, 0.1), row("edge", 9, 10, 0.4)]);
    expect(r!.contenders).toContain("tiny");
    expect(r).toMatchObject({ method: "edge", reason: "faster" });
    expect(recommend([row("cnn", 9, 10, 9), row("tiny", 6, 10, 0.1)])).toMatchObject({ method: "cnn", reason: "accurate" });
  });

  it("says when the most accurate is also the fastest of the tied ones", () => {
    expect(recommend([row("best", 174, 200, 1), row("slow", 170, 200, 5)])!.reason).toBe("fastest");
  });

  it("breaks a speed tie by image AUROC, then accuracy", () => {
    // Same speed: the most accurate stays, ties of accuracy go to image AUROC.
    expect(recommend([row("a", 9, 10, 1, 0.8), row("b", 9, 10, 1, 0.95)])!.method).toBe("b");
    expect(recommend([row("a", 8, 10, 1), row("b", 9, 10, 1)])!.method).toBe("b");
  });

  it("ranks a method without an image AUROC below one with it", () => {
    const tie = [row("none", 180, 200, 1, null), row("some", 180, 200, 1, 0.5), row("none2", 180, 200, 1, null)];
    expect(recommend(tie)).toMatchObject({ method: "some", mostAccurate: "some" });
    expect(recommend([row("x", 180, 200, 0), row("y", 180, 200, 0)])).toMatchObject({ method: "x", speedup: 1 });
  });

  it("needs two methods with labelled test images", () => {
    expect(recommend([row("a", 9, 10, 1)])).toBeNull();
    expect(recommend([row("a", 0, 0, 1), row("b", 0, 0, 1)])).toBeNull();
  });
});
