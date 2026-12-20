import { describe, expect, it } from "vitest";
import { scoreHistogram, thresholdFromX } from "./histogram";

describe("scoreHistogram", () => {
  it("counts each group into equal bins over [0, 1]", () => {
    const h = scoreHistogram({ ok: [0, 0.05, 0.12, 0.99], ng: [0.5, 1, 1.2, -0.1] }, 10);
    expect(h.edges).toHaveLength(11);
    expect(h.edges[0]).toBe(0);
    expect(h.edges[10]).toBe(1);
    expect(h.counts.ok).toEqual([2, 1, 0, 0, 0, 0, 0, 0, 0, 1]);
    expect(h.counts.ng).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 2]); // out of range values are clamped
    expect(h.max).toBe(2);
  });

  it("handles empty groups", () => {
    const h = scoreHistogram({ ok: [], ng: [] }, 4);
    expect(h.counts.ok).toEqual([0, 0, 0, 0]);
    expect(h.max).toBe(0);
  });
});

describe("thresholdFromX", () => {
  it("maps a click inside the plot to a threshold, rounded to 0.001", () => {
    expect(thresholdFromX(10, 10, 200)).toBe(0);
    expect(thresholdFromX(110, 10, 200)).toBe(0.5);
    expect(thresholdFromX(210, 10, 200)).toBe(1);
    expect(thresholdFromX(500, 10, 200)).toBe(1);
    expect(thresholdFromX(0, 10, 200)).toBe(0);
    expect(thresholdFromX(77.77, 10, 200)).toBe(0.339);
  });
});
