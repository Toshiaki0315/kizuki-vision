import { describe, expect, it } from "vitest";
import { summarize, type Outcome } from "./summary";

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
    expect(s).toEqual({ labelled: 5, correct: 3, accuracy: 0.6, recall: 0.5, fpr: 1 / 3, meanIou: 0.25 });
  });

  it("returns null for rates without data", () => {
    expect(summarize([o(null, "OK")])).toEqual({
      labelled: 0,
      correct: 0,
      accuracy: null,
      recall: null,
      fpr: null,
      meanIou: null,
    });
  });
});
