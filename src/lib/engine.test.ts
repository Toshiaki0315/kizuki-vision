import { describe, expect, it, vi } from "vitest";
import { createEngine } from "./engine";

describe("engine client", () => {
  it("sends commands through engine_request", async () => {
    const invoke = vi.fn().mockResolvedValue([{ id: "pixel_zscore" }]);
    const engine = createEngine(invoke);
    await expect(engine.listMethods()).resolves.toEqual([{ id: "pixel_zscore" }]);
    expect(invoke).toHaveBeenCalledWith("engine_request", { payload: { cmd: "list_methods" } });
  });

  it("passes dataset and method arguments", async () => {
    const invoke = vi.fn().mockResolvedValue({});
    const engine = createEngine(invoke);
    await engine.listDatasets("/root/samples");
    await engine.analyzeAll("padim_lite", "/root/samples/PCB-Trace", 64);
    expect(invoke.mock.calls.map((c) => c[1].payload)).toEqual([
      { cmd: "list_datasets", root: "/root/samples" },
      { cmd: "analyze_all", method: "padim_lite", dataset: "/root/samples/PCB-Trace", size: 64 },
    ]);
  });

  it("asks Rust for the project root", async () => {
    const invoke = vi.fn().mockResolvedValue("/proj");
    await expect(createEngine(invoke).projectRoot()).resolves.toBe("/proj");
    expect(invoke).toHaveBeenCalledWith("project_root", undefined);
  });

  it("propagates engine errors", async () => {
    const engine = createEngine(vi.fn().mockRejectedValue("Unknown method: x"));
    await expect(engine.analyzeAll("x", "/d", 64)).rejects.toBe("Unknown method: x");
  });
});

describe("openFolder", () => {
  it("asks the engine to open a folder", async () => {
    const invoke = vi.fn().mockResolvedValue([]);
    await createEngine(invoke).openFolder("/data/Screws");
    expect(invoke).toHaveBeenCalledWith("engine_request", { payload: { cmd: "open_folder", path: "/data/Screws" } });
  });
});
