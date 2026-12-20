import { describe, expect, it, vi } from "vitest";
import type { AnalysisResult } from "./engine";
import { ResultStore } from "./results";

const o = (size: number, preprocess: "none" | "align" = "none") => ({ size, preprocess });

const fake = (method: string, size = 64) => ({ fit: { method, width: size }, images: [] }) as unknown as AnalysisResult;

function engine(fail: string[] = []) {
  return {
    analyzeAll: vi.fn(async (method: string, _dataset: string, opts: { size: number }) => {
      if (fail.includes(method)) throw `boom ${method}`;
      return fake(method, opts.size);
    }),
  };
}

describe("ResultStore", () => {
  it("caches per method, dataset and resolution", async () => {
    const e = engine();
    const store = new ResultStore(e);
    expect(store.get("a", "/d", o(64))).toBeUndefined();
    await store.analyze("a", "/d", o(64));
    await store.analyze("a", "/d", o(64));
    await store.analyze("a", "/other", o(64));
    await store.analyze("a", "/d", o(128));
    expect(e.analyzeAll.mock.calls).toEqual([
      ["a", "/d", o(64)],
      ["a", "/other", o(64)],
      ["a", "/d", o(128)],
    ]);
    expect(store.get("a", "/d", o(64))).toEqual(fake("a"));
    expect(store.get("a", "/d", o(128))).toEqual(fake("a", 128));
    expect(store.get("a", "/d", o(96))).toBeUndefined();
  });

  it("keeps preprocessed analyses apart", async () => {
    const e = engine();
    const store = new ResultStore(e);
    await store.analyze("a", "/d", o(64));
    await store.analyze("a", "/d", o(64, "align"));
    expect(e.analyzeAll).toHaveBeenCalledTimes(2);
    expect(store.get("a", "/d", o(64, "align"))).toBeDefined();
  });

  it("keeps analyses with other excluded training images apart", async () => {
    const e = engine();
    const store = new ResultStore(e);
    await store.analyze("a", "/d", o(64));
    await store.analyze("a", "/d", { ...o(64), exclude: ["x.png"] });
    await store.analyze("a", "/d", { ...o(64), exclude: [] });
    expect(e.analyzeAll).toHaveBeenCalledTimes(2);
    expect(store.get("a", "/d", { ...o(64), exclude: ["x.png"] })).toBeDefined();
    expect(store.get("a", "/d", { ...o(64), exclude: ["y.png"] })).toBeUndefined();
  });

  it("forgets a dataset's analyses (its files changed), also one still running, and keeps the others", async () => {
    const e = engine();
    const store = new ResultStore(e);
    await store.analyze("a", "/d", o(64));
    await store.analyze("a", "/d2", o(64));
    const running = store.analyze("b", "/d", o(64)); // asked before the files changed
    store.forget("/d");
    await running;
    expect(store.get("a", "/d", o(64))).toBeUndefined();
    expect(store.get("b", "/d", o(64))).toBeUndefined();
    expect(store.get("a", "/d2", o(64))).toEqual(fake("a"));
    await store.analyze("a", "/d", o(64));
    await store.analyze("b", "/d", o(64));
    expect(e.analyzeAll).toHaveBeenCalledTimes(5);
    expect(store.get("b", "/d", o(64))).toEqual(fake("b"));
  });

  it("shares a request that is still running", async () => {
    const e = engine();
    const store = new ResultStore(e);
    const [x, y] = await Promise.all([store.analyze("a", "/d", o(64)), store.analyze("a", "/d", o(64))]);
    expect(x).toBe(y);
    expect(e.analyzeAll).toHaveBeenCalledTimes(1);
  });

  it("does not cache failures", async () => {
    const e = engine(["bad"]);
    const store = new ResultStore(e);
    await expect(store.analyze("bad", "/d", o(64))).rejects.toBe("boom bad");
    await expect(store.analyze("bad", "/d", o(64))).rejects.toBe("boom bad");
    expect(e.analyzeAll).toHaveBeenCalledTimes(2);
  });

  it("analyzes many methods one by one, reporting progress and errors", async () => {
    const e = engine(["b"]);
    const store = new ResultStore(e);
    const progress: string[] = [];
    const out = await store.analyzeMany(["a", "b", "c"], "/d", o(64), (done, total, running) =>
      progress.push(`${done}/${total} ${running.join(",")}`),
    );
    expect(out.results.map((r) => r.fit.method)).toEqual(["a", "c"]);
    expect(out.errors).toEqual([{ method: "b", error: "boom b" }]);
    expect(progress).toEqual(["0/3 a", "1/3 b", "2/3 c", "3/3 "]);
  });

  it("analyzes many without a progress or cancel callback", async () => {
    const out = await new ResultStore(engine()).analyzeMany(["a", "b"], "/d", o(64));
    expect(out.results.map((r) => r.fit.method)).toEqual(["a", "b"]);
  });

  it("stops a batch when cancelled", async () => {
    const store = new ResultStore(engine());
    let calls = 0;
    const out = await store.analyzeMany(["a", "b", "c"], "/d", o(64), () => {}, () => ++calls > 1);
    expect(out.results.map((r) => r.fit.method)).toEqual(["a"]);
    expect(out.cancelled).toBe(true);
  });

  describe("in parallel", () => {
    /** An engine whose analyses finish only when the test resolves them. */
    function manual() {
      const waiting = new Map<string, () => void>();
      let running = 0;
      let peak = 0;
      const e = {
        analyzeAll: vi.fn(
          (method: string, _d: string, opts: { size: number }) =>
            new Promise<AnalysisResult>((resolve, reject) => {
              peak = Math.max(peak, ++running);
              waiting.set(method, () => {
                running--;
                if (method.startsWith("bad")) reject(`boom ${method}`);
                else resolve(fake(method, opts.size));
              });
            }),
        ),
      };
      const finish = async (method: string) => {
        waiting.get(method)!();
        waiting.delete(method);
        for (let i = 0; i < 5; i++) await Promise.resolve();
      };
      return { e, finish, started: () => [...waiting.keys()], peak: () => peak };
    }

    it("keeps up to `concurrency` analyses running and reports them", async () => {
      const m = manual();
      const store = new ResultStore(m.e);
      const progress: string[] = [];
      const batch = store.analyzeMany(
        ["a", "b", "c", "d", "e"],
        "/d",
        o(64),
        (done, total, running) => progress.push(`${done}/${total} ${running.join(",")}`),
        () => false,
        2,
      );
      await Promise.resolve();
      expect(m.started()).toEqual(["a", "b"]);
      await m.finish("b"); // finishing out of order frees a slot for c
      expect(m.started()).toEqual(["a", "c"]);
      await m.finish("a");
      await m.finish("c");
      await m.finish("d");
      await m.finish("e");
      const out = await batch;
      expect(m.peak()).toBe(2);
      expect(out.results.map((r) => r.fit.method)).toEqual(["a", "b", "c", "d", "e"]); // input order
      expect(progress[0]).toBe("0/5 a,b");
      expect(progress).toContain("1/5 a,c");
      expect(progress.at(-1)).toBe("5/5 ");
    });

    it("collects errors without stopping the others", async () => {
      const m = manual();
      const store = new ResultStore(m.e);
      const batch = store.analyzeMany(["a", "bad1", "c"], "/d", o(64), () => {}, () => false, 3);
      await Promise.resolve();
      expect(m.started()).toEqual(["a", "bad1", "c"]);
      for (const x of ["bad1", "c", "a"]) await m.finish(x);
      const out = await batch;
      expect(out.results.map((r) => r.fit.method)).toEqual(["a", "c"]);
      expect(out.errors).toEqual([{ method: "bad1", error: "boom bad1" }]);
    });

    it("starts nothing new once cancelled but waits for the running ones", async () => {
      const m = manual();
      const store = new ResultStore(m.e);
      let cancelled = false;
      const batch = store.analyzeMany(["a", "b", "c", "d"], "/d", o(64), () => {}, () => cancelled, 2);
      await Promise.resolve();
      cancelled = true;
      await m.finish("a");
      await m.finish("b");
      const out = await batch;
      expect(m.e.analyzeAll).toHaveBeenCalledTimes(2);
      expect(out.cancelled).toBe(true);
      expect(out.results.map((r) => r.fit.method)).toEqual(["a", "b"]);
    });
  });
});
