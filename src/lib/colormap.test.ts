import { describe, expect, it } from "vitest";
import { heatColor, renderHeatmap, renderOverlay } from "./colormap";

describe("heatColor", () => {
  it("goes from dark blue through to red", () => {
    const [r0, , b0] = heatColor(0);
    const [r1, , b1] = heatColor(1);
    expect(b0).toBeGreaterThan(r0);
    expect(r1).toBeGreaterThan(b1);
    expect(r1).toBeGreaterThan(200);
  });

  it("clamps out-of-range and NaN values", () => {
    expect(heatColor(-1)).toEqual(heatColor(0));
    expect(heatColor(5)).toEqual(heatColor(1));
    expect(heatColor(Number.NaN)).toEqual(heatColor(0));
  });

  it("is monotonic in red for the upper half", () => {
    const reds = [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => heatColor(v)[0]);
    expect([...reds].sort((a, b) => a - b)).toEqual(reds);
  });
});

describe("renderHeatmap", () => {
  it("returns opaque RGBA pixels", () => {
    const px = renderHeatmap(Float32Array.from([0, 1]));
    expect(px).toHaveLength(8);
    expect([px[3], px[7]]).toEqual([255, 255]);
    expect(Array.from(px.slice(4, 7))).toEqual(heatColor(1));
  });
});

describe("renderOverlay", () => {
  it("tints masked pixels red and keeps the rest", () => {
    const base = Uint8ClampedArray.from([100, 100, 100, 255, 100, 100, 100, 255]);
    const out = renderOverlay(base, Uint8Array.from([1, 0]), 0.5);
    expect(Array.from(out.slice(0, 4))).toEqual([178, 50, 50, 255]);
    expect(Array.from(out.slice(4))).toEqual([100, 100, 100, 255]);
    expect(Array.from(base.slice(0, 3))).toEqual([100, 100, 100]);
  });
});
