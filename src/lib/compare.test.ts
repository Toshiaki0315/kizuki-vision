import { describe, expect, it, vi } from "vitest";
import parity from "./__fixtures__/parity.json";
import { auroc, compareRow, CompareRowCache, indistinguishableFromBest, sortRows, type CompareRow } from "./compare";
import { wilson } from "./summary";
import type { AnalysisResult } from "./engine";

describe("auroc (parity with methods/compare.py)", () => {
  it.each(parity.auroc_cases)("case %#", (c) => {
    const got = auroc(c.labels.map(Boolean), c.scores);
    if (c.auroc === null) expect(got).toBeNull();
    else expect(got).toBeCloseTo(c.auroc, 4);
  });
});

const W = 4;
const flat = (v: number) => Array(16).fill(v);
const square = (v: number) => {
  const m = flat(0.1);
  [5, 6, 9, 10].forEach((i) => (m[i] = v));
  return m;
};
const gt = Array(16).fill(0);
[5, 6, 9, 10].forEach((i) => (gt[i] = 1));

const result = (method: string, ngPeak: number): AnalysisResult => ({
  fit: {
    method,
    width: W,
    height: W,
    auto_threshold: 0.3,
    calibration: {},
    calibration_maps: [flat(0.2), flat(0.3)],
    train_names: null,
    excluded: [],
    excluded_maps: [],
    fit_ms: 40,
    cached: false,
  },
  images: [
    { image: "ng_a.png", expected: "NG", input_png: "", anomaly_map: square(ngPeak), gt_mask: gt, inference_ms: 2 },
    { image: "ok_a.png", expected: "OK", input_png: "", anomaly_map: flat(0.25), gt_mask: null, inference_ms: 4 },
    { image: "ok_b.png", expected: "OK", input_png: "", anomaly_map: square(0.5), gt_mask: null, inference_ms: 6 },
  ],
});

describe("compareRow", () => {
  it("scores a method with its own auto threshold for the min area", () => {
    const row = compareRow(result("good", 0.9), 2);
    expect(row).toEqual({
      method: "good",
      // Two normals (0.2, 0.3): their fitted bound, mean + z(0.99) * sd, not just above 0.3.
      autoThreshold: 0.414499,
      imageAuroc: 1,
      pixelAuroc: null,
      accuracy: 2 / 3,
      recall: 1,
      fpr: 0.5,
      meanIou: 1,
      fitMs: 40,
      inferMs: 4,
      ci: { accuracy: wilson(2, 3), recall: wilson(1, 1), fpr: wilson(1, 2) },
    });
  });

  it("follows min area: regions smaller than it are ignored", () => {
    const row = compareRow(result("good", 0.9), 5);
    expect(row).toMatchObject({ recall: 0, fpr: 0, accuracy: 2 / 3 });
  });

  it("ranks by max score for image AUROC", () => {
    expect(compareRow(result("weak", 0.4), 2).imageAuroc).toBe(0.5);
  });

  it("takes pixel AUROC from the engine (threshold free, so min area does not matter)", () => {
    const r = { ...result("good", 0.9), pixel_auroc: 0.8765 };
    expect(compareRow(r, 2).pixelAuroc).toBe(0.8765);
    expect(compareRow(r, 5).pixelAuroc).toBe(0.8765);
  });
});

describe("sortRows", () => {
  const row = (method: string, imageAuroc: number | null, fpr: number | null): CompareRow => ({
    method,
    autoThreshold: 0.5,
    imageAuroc,
    pixelAuroc: null,
    accuracy: 0.5,
    recall: 0.5,
    fpr,
    meanIou: null,
    fitMs: 1,
    inferMs: 1,
    ci: { accuracy: null, recall: null, fpr: null },
  });
  const rows = [row("a", 0.7, 0.1), row("b", null, 0.3), row("c", 0.9, null), row("d", 0.8, 0)];

  it("sorts descending or ascending and keeps nulls last", () => {
    expect(sortRows(rows, "imageAuroc", "desc").map((r) => r.method)).toEqual(["c", "d", "a", "b"]);
    expect(sortRows(rows, "fpr", "asc").map((r) => r.method)).toEqual(["d", "a", "b", "c"]);
  });

  it("does not modify the input and breaks ties by method id", () => {
    const tied = [row("z", 0.5, 0), row("m", 0.5, 0)];
    expect(sortRows(tied, "imageAuroc", "desc").map((r) => r.method)).toEqual(["m", "z"]);
    expect(tied.map((r) => r.method)).toEqual(["z", "m"]);
  });
});

describe("CompareRowCache", () => {
  it("computes a row once per analysis result and min area", () => {
    const compute = vi.fn((r: AnalysisResult, minArea: number, _fpr?: number) => ({ method: r.fit.method, minArea }) as unknown as CompareRow);
    const cache = new CompareRowCache(compute);
    const a = { fit: { method: "a" } } as unknown as AnalysisResult;
    const b = { fit: { method: "b" } } as unknown as AnalysisResult;
    expect(cache.get(a, 20)).toBe(cache.get(a, 20));
    cache.get(a, 30);
    cache.get(b, 20);
    cache.get(b, 20);
    expect(compute.mock.calls.map(([r, m]) => `${r.fit.method}:${m}`)).toEqual(["a:20", "a:30", "b:20"]);
  });

  it("keeps rows for each allowed false-positive rate apart", () => {
    const compute = vi.fn((r: AnalysisResult, _minArea: number, _fpr: number) => ({ method: r.fit.method }) as unknown as CompareRow);
    const cache = new CompareRowCache(compute);
    const a = { fit: { method: "a" } } as unknown as AnalysisResult;
    cache.get(a, 20);
    cache.get(a, 20, 0.05);
    cache.get(a, 20, 0.05);
    expect(compute.mock.calls.map((c) => c[2])).toEqual([0, 0.05]);
  });

  it("uses compareRow by default", () => {
    const r = { fit: { method: "m", width: 1, height: 1, calibration_maps: [], fit_ms: 1 }, images: [] } as unknown as AnalysisResult;
    expect(new CompareRowCache().get(r, 1)).toEqual(compareRow(r, 1));
  });
});

describe("indistinguishableFromBest", () => {
  const row = (method: string, correct: number, n: number): CompareRow => ({
    method,
    autoThreshold: 0.5,
    imageAuroc: null,
    pixelAuroc: null,
    accuracy: correct / n,
    recall: correct / n,
    fpr: (n - correct) / n,
    meanIou: null,
    fitMs: 1,
    inferMs: 1,
    ci: { accuracy: wilson(correct, n), recall: wilson(correct, n), fpr: wilson(n - correct, n) },
  });

  it("names the methods whose interval overlaps the best one's", () => {
    const rows = [row("best", 10, 10), row("close", 8, 10), row("far", 2, 10)];
    expect(indistinguishableFromBest(rows, "accuracy")).toEqual(new Set(["best", "close"]));
    // For the false-positive rate the lowest is best.
    expect(indistinguishableFromBest(rows, "fpr")).toEqual(new Set(["best", "close"]));
  });

  it("separates more with more images", () => {
    const rows = [row("best", 100, 100), row("close", 80, 100)];
    expect(indistinguishableFromBest(rows, "accuracy")).toEqual(new Set(["best"]));
  });

  it("is empty for other columns, a single row or no rates", () => {
    const rows = [row("a", 10, 10), row("b", 9, 10)];
    expect(indistinguishableFromBest(rows, "imageAuroc").size).toBe(0);
    expect(indistinguishableFromBest([rows[0]], "accuracy").size).toBe(0);
    const none = { ...rows[0], accuracy: null, ci: { accuracy: null, recall: null, fpr: null } };
    expect(indistinguishableFromBest([none, { ...none, method: "c" }], "accuracy").size).toBe(0);
  });
});
