import { describe, expect, it } from "vitest";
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
