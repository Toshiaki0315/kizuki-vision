import { describe, expect, it, vi } from "vitest";
import type { AnalysisResult } from "./engine";
import { ResultStore } from "./results";

const fake = (method: string) => ({ fit: { method }, images: [] }) as unknown as AnalysisResult;

function engine(fail: string[] = []) {
  return {
    analyzeAll: vi.fn(async (method: string, _dataset: string, _size: number) => {
      if (fail.includes(method)) throw `boom ${method}`;
      return fake(method);
    }),
  };
}

describe("ResultStore", () => {
  it("caches per method and dataset", async () => {
    const e = engine();
    const store = new ResultStore(e, 64);
    expect(store.get("a", "/d")).toBeUndefined();
    await store.analyze("a", "/d");
    await store.analyze("a", "/d");
    await store.analyze("a", "/other");
    expect(e.analyzeAll.mock.calls).toEqual([
      ["a", "/d", 64],
      ["a", "/other", 64],
    ]);
    expect(store.get("a", "/d")).toEqual(fake("a"));
  });

  it("shares a request that is still running", async () => {
    const e = engine();
    const store = new ResultStore(e, 64);
    const [x, y] = await Promise.all([store.analyze("a", "/d"), store.analyze("a", "/d")]);
    expect(x).toBe(y);
    expect(e.analyzeAll).toHaveBeenCalledTimes(1);
  });

  it("does not cache failures", async () => {
    const e = engine(["bad"]);
    const store = new ResultStore(e, 64);
    await expect(store.analyze("bad", "/d")).rejects.toBe("boom bad");
    await expect(store.analyze("bad", "/d")).rejects.toBe("boom bad");
    expect(e.analyzeAll).toHaveBeenCalledTimes(2);
  });

  it("analyzes many methods one by one, reporting progress and errors", async () => {
    const e = engine(["b"]);
    const store = new ResultStore(e, 64);
    const progress: string[] = [];
    const out = await store.analyzeMany(["a", "b", "c"], "/d", (done, total, method) =>
      progress.push(`${done}/${total} ${method}`),
    );
    expect(out.results.map((r) => r.fit.method)).toEqual(["a", "c"]);
    expect(out.errors).toEqual([{ method: "b", error: "boom b" }]);
    expect(progress).toEqual(["0/3 a", "1/3 b", "2/3 c", "3/3 "]);
  });

  it("stops a batch when cancelled", async () => {
    const store = new ResultStore(engine(), 64);
    let calls = 0;
    const out = await store.analyzeMany(["a", "b", "c"], "/d", () => {}, () => ++calls > 1);
    expect(out.results.map((r) => r.fit.method)).toEqual(["a"]);
    expect(out.cancelled).toBe(true);
  });
});
