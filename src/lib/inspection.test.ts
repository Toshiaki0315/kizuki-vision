import { describe, expect, it } from "vitest";
import { inspectTraining, quantile, upperFence } from "./inspection";

describe("quantile", () => {
  it("interpolates linearly like numpy's default", () => {
    expect(quantile([1, 2, 3, 4], 0.5)).toBe(2.5);
    expect(quantile([4, 1, 3, 2], 0.75)).toBe(3.25);
    expect(quantile([7], 0.25)).toBe(7);
  });
});

describe("upperFence", () => {
  it("is Q3 + 1.5 IQR, the box plot's outlier line", () => {
    // Q1 = 2.75, Q3 = 6.25 -> IQR 3.5 -> fence 6.25 + 5.25
    expect(upperFence([1, 2, 3, 4, 5, 6, 7, 8])).toBeCloseTo(11.5);
  });

  it("needs a few images to say anything", () => {
    expect(upperFence([0.2, 0.9, 0.3])).toBeNull();
    expect(upperFence([])).toBeNull();
  });
});

describe("inspectTraining", () => {
  const names = ["a.png", "b.png", "c.png", "d.png", "e.png", "f.png"];
  const scores = [0.2, 0.25, 0.95, 0.22, 0.3, 0.24];

  it("ranks the training images by held-out score and flags the outliers", () => {
    const rows = inspectTraining(names, scores);
    expect(rows.map((r) => r.image)).toEqual(["c.png", "e.png", "b.png", "f.png", "d.png", "a.png"]);
    expect(rows[0]).toEqual({ index: 2, image: "c.png", score: 0.95, rank: 1, outlier: true, excluded: false });
    expect(rows.filter((r) => r.outlier).map((r) => r.image)).toEqual(["c.png"]);
  });

  it("flags nothing when the scores are alike or too few", () => {
    expect(inspectTraining(names, [0.2, 0.21, 0.22, 0.23, 0.24, 0.25]).some((r) => r.outlier)).toBe(false);
    expect(inspectTraining(names.slice(0, 3), [0.1, 0.1, 0.9]).some((r) => r.outlier)).toBe(false);
  });

  it("keeps the training order among equal scores", () => {
    const rows = inspectTraining(["x", "y", "z"], [0.5, 0.5, 0.5]);
    expect(rows.map((r) => r.index)).toEqual([0, 1, 2]);
  });

  it("lists the left-out images after the others, without counting them in the fence", () => {
    const rows = inspectTraining(names, scores, { names: ["x.png", "y.png"], scores: [0.1, 0.99] });
    expect(rows.map((r) => r.image)).toEqual(["c.png", "e.png", "b.png", "f.png", "d.png", "a.png", "y.png", "x.png"]);
    expect(rows[6]).toEqual({ index: 1, image: "y.png", score: 0.99, rank: null, outlier: false, excluded: true });
    expect(rows[0].excluded).toBe(false);
    expect(rows[0].outlier).toBe(true);
  });
});
