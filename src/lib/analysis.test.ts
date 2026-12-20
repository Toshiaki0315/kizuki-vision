import { describe, expect, inject, it } from "vitest";
import parity from "./__fixtures__/parity.json";
import {
  autoThreshold,
  extractBBoxes,
  iou,
  judge,
  regionScore,
  type ScoreMap,
} from "./analysis";

const { width, height } = parity;
const map = (name: string): ScoreMap => ({
  width,
  height,
  data: Float32Array.from((parity.maps as Record<string, number[]>)[name]),
});

describe("parity with methods/base.py", () => {
  it.each(parity.bbox_cases)("bboxes $map thr=$threshold min=$min_area", (c) => {
    const got = extractBBoxes(map(c.map), c.threshold, c.min_area);
    expect(got.map(({ maxScore, ...b }) => ({ ...b, max_score: maxScore }))).toEqual(
      c.bboxes.map((b) => ({ ...b, max_score: expect.closeTo(b.max_score, 5) })),
    );
  });

  it.each(parity.region_scores)("region score $map min=$min_area", (c) => {
    expect(regionScore(map(c.map), c.min_area)).toBeCloseTo(c.region_score, 5);
  });

  it.each(parity.auto_threshold.cases)("auto threshold min=$min_area", (c) => {
    const normals = parity.auto_threshold.normals.map(map);
    expect(autoThreshold(normals, c.min_area)).toBeCloseTo(c.auto_threshold, 6);
  });
  it.each(parity.auto_threshold_fpr.cases)("auto threshold min=$min_area allowed=$allowed_fpr", (c) => {
    const normals = parity.auto_threshold_fpr.normals.map(map);
    expect(autoThreshold(normals, c.min_area, c.allowed_fpr)).toBeCloseTo(c.auto_threshold, 6);
  });
});

describe("allowed false-positive rate", () => {
  const block = (v: number): ScoreMap => {
    const data = new Float32Array(36).fill(0.1);
    for (const i of [7, 8, 9, 13, 14, 15, 19, 20, 21]) data[i] = v;
    return { width: 6, height: 6, data };
  };
  const peaks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97];
  const maps = peaks.map(block);

  it("lets that share of the normals be NG", () => {
    expect(autoThreshold(maps, 9)).toBeCloseTo(0.97, 5);
    expect(autoThreshold(maps, 9, 0.1)).toBeCloseTo(0.95, 5);
    expect(autoThreshold(maps, 9, 0.15)).toBeCloseTo(0.95, 5);
    expect(autoThreshold(maps, 9, 0.2)).toBeCloseTo(0.9, 5);
    // order of the maps does not matter (the search starts from the highest peaks)
    expect(autoThreshold([...maps].reverse(), 9, 0.3)).toBeCloseTo(0.8, 5);
  });

  it("rejects rates outside [0, 1)", () => {
    expect(() => autoThreshold(maps, 9, -0.1)).toThrow(RangeError);
    expect(() => autoThreshold(maps, 9, 1)).toThrow(RangeError);
  });
});

describe("edge cases", () => {
  const tiny: ScoreMap = { width: 2, height: 2, data: Float32Array.from([0.9, 0.1, 0.1, 0.1]) };

  it("region score is 0 when no region can reach min area", () => {
    expect(regionScore(tiny, 5)).toBe(0);
  });

  it("auto threshold defaults to 0.5 without normals and is clipped", () => {
    expect(autoThreshold([], 20)).toBe(0.5);
    expect(autoThreshold([tiny], 1)).toBeCloseTo(0.9, 5);
    const hot: ScoreMap = { width: 1, height: 1, data: Float32Array.from([1]) };
    expect(autoThreshold([hot], 1)).toBe(0.99);
    expect(autoThreshold([tiny], 5)).toBe(0.05);
  });

  it("4-connectivity splits diagonal neighbours", () => {
    const diag: ScoreMap = { width: 2, height: 2, data: Float32Array.from([1, 0, 0, 1]) };
    expect(extractBBoxes(diag, 0.5, 1)).toHaveLength(1);
    expect(extractBBoxes(diag, 0.5, 1, 4)).toHaveLength(2);
  });
});

describe("judge", () => {
  it("is NG when a region survives and reports areas and a mask", () => {
    const r = judge(map("blob"), 0.75, 5);
    expect(r.label).toBe("NG");
    expect(r.bboxes).toHaveLength(1);
    expect(r.defectArea).toBe(28);
    expect(r.maxScore).toBeCloseTo(0.99, 5);
    expect(r.mask.reduce((a, v) => a + v, 0)).toBe(28);
  });

  it("is OK when nothing passes", () => {
    const r = judge(map("flat"), 0.5, 1);
    expect(r).toMatchObject({ label: "OK", bboxes: [], defectArea: 0 });
  });
});

describe("iou", () => {
  it("compares binary masks", () => {
    const a = Uint8Array.from([1, 1, 0, 0]);
    expect(iou(a, Uint8Array.from([1, 0, 1, 0]))).toBeCloseTo(1 / 3);
    expect(iou(a, a)).toBe(1);
  });

  it("is 1 when both are empty and 0 when only one is", () => {
    const empty = new Uint8Array(4);
    expect(iou(empty, empty)).toBe(1);
    expect(iou(empty, Uint8Array.from([1, 0, 0, 0]))).toBe(0);
  });

  it("rejects masks of different size", () => {
    expect(() => iou(new Uint8Array(2), new Uint8Array(3))).toThrow();
  });
});

describe("regionScore matches the threshold search it replaces", () => {
  /** The original definition: highest map value whose thresholded mask has a region of >= minArea. */
  function reference(m: ScoreMap, minArea: number, conn: 4 | 8): number {
    const vals = [...new Set(Array.from(m.data))].sort((a, b) => b - a);
    for (const t of vals) {
      if (extractBBoxes(m, t, minArea, conn).length > 0) return t;
    }
    return 0;
  }

  function randomMap(seed: number, width: number, height: number, levels: number): ScoreMap {
    let s = seed;
    const rand = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
    // Few distinct levels -> many ties; smooth blobs -> realistic regions.
    const data = new Float32Array(width * height);
    const cx = rand() * width;
    const cy = rand() * height;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const blob = Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (2 + rand() * 6) ** 2));
        data[y * width + x] = Math.round(Math.min(1, 0.6 * blob + 0.4 * rand()) * levels) / levels;
      }
    return { width, height, data };
  }

  it.each([4, 8] as const)("on random maps with ties (%i-connectivity)", (conn) => {
    for (let seed = 1; seed <= 60; seed++) {
      const m = randomMap(seed, 3 + (seed % 17), 2 + (seed % 11), seed % 3 === 0 ? 4 : 50);
      for (const minArea of [1, 2, 5, 13]) {
        expect(regionScore(m, minArea, conn), `seed ${seed} minArea ${minArea}`).toBe(reference(m, minArea, conn));
      }
    }
  });

  it("gives the same answer for plain arrays, Float32Array and negative or NaN values", () => {
    for (let seed = 1; seed <= 20; seed++) {
      const m = randomMap(seed, 9, 7, 30);
      const plain = { ...m, data: Array.from(m.data) };
      const shifted = { ...m, data: Float32Array.from(m.data, (v, i) => (i % 5 === 0 ? -v : v)) };
      const holes = { ...m, data: Float32Array.from(m.data, (v, i) => (i % 7 === 0 ? NaN : v)) };
      for (const minArea of [1, 4]) {
        expect(regionScore(plain, minArea)).toBe(regionScore(m, minArea));
        expect(regionScore(shifted, minArea)).toBe(reference(shifted, minArea, 8));
        expect(regionScore(holes, minArea)).toBe(reference(holes, minArea, 8));
      }
    }
  });

  it("returns 0 for an empty map and when no region is big enough", () => {
    expect(regionScore({ width: 0, height: 0, data: [] }, 1)).toBe(0);
    const diagonal = { width: 2, height: 2, data: [1, 0.2, 0.2, 1] };
    expect(regionScore(diagonal, 2, 8)).toBe(1); // the corners touch diagonally
    expect(regionScore(diagonal, 2, 4)).toBeCloseTo(0.2, 6);
    expect(regionScore(diagonal, 5, 8)).toBe(0);
  });

  it("is fast enough to recompute the auto threshold from 100 maps at 128x96", () => {
    const maps = Array.from({ length: 100 }, (_, i) => randomMap(i + 1, 128, 96, 65535));
    const t0 = performance.now();
    autoThreshold(maps, 80);
    // Coverage instrumentation slows this loop down several times.
    expect(performance.now() - t0).toBeLessThan(inject("coverage") ? 1500 : 150);
  });
});
