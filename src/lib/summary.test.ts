import { describe, expect, it } from "vitest";
import { overlaps, summarize, wilson, type Outcome } from "./summary";

const o = (expected: "OK" | "NG" | null, label: "OK" | "NG", iou: number | null = null): Outcome => ({
  expected,
  label,
  iou,
});

describe("summarize", () => {
  it("computes accuracy, recall, FPR and mean IoU over labelled images", () => {
    const s = summarize([
      o("NG", "NG", 0.5),
      o("NG", "OK", 0),
      o("OK", "OK"),
      o("OK", "NG"),
      o("OK", "OK"),
      o(null, "NG"),
    ]);
    expect(s).toMatchObject({ labelled: 5, correct: 3, accuracy: 0.6, recall: 0.5, fpr: 1 / 3, meanIou: 0.25 });
    expect(s.accuracyCi).toEqual(wilson(3, 5));
    expect(s.recallCi).toEqual(wilson(1, 2));
    expect(s.fprCi).toEqual(wilson(1, 3));
  });

  it("returns null for rates without data", () => {
    expect(summarize([o(null, "OK")])).toEqual({
      labelled: 0,
      correct: 0,
      accuracy: null,
      recall: null,
      fpr: null,
      meanIou: null,
      accuracyCi: null,
      recallCi: null,
      fprCi: null,
    });
  });
});

describe("wilson", () => {
  it("gives the 95% Wilson score interval of a rate", () => {
    const [lo, hi] = wilson(9, 10)!;
    expect(lo).toBeCloseTo(0.5958, 4);
    expect(hi).toBeCloseTo(0.9821, 4);
  });

  it("stays inside [0, 1] at 0% and 100%", () => {
    expect(wilson(0, 10)![0]).toBe(0);
    expect(wilson(0, 10)![1]).toBeCloseTo(0.2775, 4);
    expect(wilson(10, 10)![0]).toBeCloseTo(0.7225, 4);
    expect(wilson(10, 10)![1]).toBe(1);
  });

  it("narrows with more images", () => {
    const width = ([lo, hi]: [number, number]) => hi - lo;
    expect(width(wilson(90, 100)!)).toBeLessThan(width(wilson(9, 10)!) / 2);
  });

  it("is null without images", () => {
    expect(wilson(0, 0)).toBeNull();
  });
});

describe("overlaps", () => {
  it("tells whether two intervals share any value", () => {
    expect(overlaps([0.1, 0.5], [0.4, 0.9])).toBe(true);
    expect(overlaps([0.1, 0.3], [0.4, 0.9])).toBe(false);
    expect(overlaps([0.1, 0.4], [0.4, 0.9])).toBe(true);
  });
});
