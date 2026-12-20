import { describe, expect, it } from "vitest";
import type { CompareRow } from "./compare";
import { bestPerSetting, recommendSetting, runPool, searchGrid, sameSetting, type Setting } from "./search";
import { wilson } from "./summary";

const row = (method: string, correct: number, n: number, inferMs: number, imageAuroc = 0.9): CompareRow => ({
  method,
  autoThreshold: 0.5,
  imageAuroc,
  pixelAuroc: null,
  accuracy: n ? correct / n : null,
  recall: null,
  fpr: null,
  meanIou: null,
  fitMs: 1,
  inferMs,
  ci: { accuracy: wilson(correct, n), recall: null, fpr: null },
});
const s = (size: number, preprocess: "none" | "align"): Setting => ({ size, preprocess });

describe("searchGrid", () => {
  it("tries every resolution with and without alignment", () => {
    const grid = searchGrid();
    expect(grid).toHaveLength(8);
    expect(grid[0]).toEqual(s(64, "none"));
    expect(grid[1]).toEqual(s(64, "align"));
    expect(grid.at(-1)).toEqual(s(160, "align"));
    expect(sameSetting(grid[0], s(64, "none"))).toBe(true);
    expect(sameSetting(grid[0], grid[1])).toBe(false);
  });
});

describe("picking the setting", () => {
  const results = [
    { setting: s(64, "none"), rows: [row("a", 140, 200, 1), row("b", 150, 200, 2)] },
    { setting: s(128, "align"), rows: [row("a", 186, 200, 4), row("b", 175, 200, 9)] },
    { setting: s(96, "align"), rows: [row("a", 180, 200, 2), row("b", 120, 200, 3)] },
    { setting: s(160, "none"), rows: [row("a", 0, 0, 1)] }, // nothing labelled
  ];

  it("lists the most accurate method of each setting", () => {
    expect(bestPerSetting(results).map((p) => [p.setting.size, p.row.method])).toEqual([
      [64, "b"],
      [128, "a"],
      [96, "a"],
    ]);
  });

  it("recommends the fastest combination as accurate as the best", () => {
    const rec = recommendSetting(results)!;
    expect(rec.mostAccurate).toMatchObject({ setting: s(128, "align"), row: { method: "a" } });
    // 96 px aligned (180/200) cannot be told apart from 186/200 and is twice as fast.
    expect(rec.pick).toMatchObject({ setting: s(96, "align"), row: { method: "a" } });
    expect(rec.reason).toBe("faster");
    // Only the best method of each setting competes (128 px "b" is not one).
    expect(rec.contenders.map((p) => `${p.setting.size}/${p.row.method}`)).toEqual(["128/a", "96/a"]);
    expect(rec.speedup).toBeCloseTo(2);
  });

  it("prefers the earlier (smaller, plainer) setting on a full tie", () => {
    const same = [s(96, "align"), s(64, "none"), s(64, "align")].map((setting) => ({ setting, rows: [row("z", 9, 10, 1)] }));
    expect(recommendSetting(same)!.pick.setting).toEqual(s(96, "align")); // first given
    expect(recommendSetting(same.slice(1))!.pick.setting).toEqual(s(64, "none"));
  });

  it("needs labelled results", () => {
    expect(recommendSetting([{ setting: s(64, "none"), rows: [row("a", 0, 0, 1)] }])).toBeNull();
    expect(bestPerSetting([])).toEqual([]);
  });
});

describe("runPool", () => {
  it("runs everything without a progress or cancel callback", async () => {
    const out = await runPool([1, 2, 3], 2, async (n) => n * 2);
    expect(out).toEqual({ results: [2, 4, 6], errors: [], cancelled: false });
  });

  it("runs every task, a few at a time, and collects failures", async () => {
    let running = 0;
    let most = 0;
    const progress: number[] = [];
    const out = await runPool(
      [1, 2, 3, 4, 5],
      2,
      async (n) => {
        running++;
        most = Math.max(most, running);
        await new Promise((r) => setTimeout(r, 5));
        running--;
        if (n === 4) throw new Error("four");
        return n * 10;
      },
      (done) => progress.push(done),
    );
    expect(most).toBe(2);
    expect(out.results).toEqual([10, 20, 30, undefined, 50]);
    expect(out.errors).toEqual([{ task: 4, error: "four" }]);
    expect(progress).toEqual([1, 2, 3, 4, 5]);
    expect(out.cancelled).toBe(false);
  });

  it("stops starting tasks once cancelled", async () => {
    let started = 0;
    const out = await runPool([1, 2, 3, 4], 1, async () => ++started, () => {}, () => started >= 2);
    expect(started).toBe(2);
    expect(out.cancelled).toBe(true);
  });
});
