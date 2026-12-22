import { describe, expect, it, vi } from "vitest";
import { createEngine, decodeMap, decodeMask } from "./engine";

describe("engine client", () => {
  it("sends commands through engine_request", async () => {
    const invoke = vi.fn().mockResolvedValue([{ id: "pixel_zscore" }]);
    const engine = createEngine(invoke);
    await expect(engine.listMethods()).resolves.toEqual([{ id: "pixel_zscore" }]);
    expect(invoke).toHaveBeenCalledWith("engine_request", { payload: { cmd: "list_methods" } });
  });

  it("passes dataset and method arguments", async () => {
    const invoke = vi.fn().mockResolvedValue({
      fit: { calibration_maps: [] },
      images: [],
      encoding: { map: "u16le-base64", mask: "u8-base64" },
    });
    const engine = createEngine(invoke);
    await engine.listDatasets("/root/samples");
    await engine.analyzeAll("padim_lite", "/root/samples/PCB-Trace", { size: 64, preprocess: "align" });
    expect(invoke.mock.calls.map((c) => c[1].payload)).toEqual([
      { cmd: "list_datasets", root: "/root/samples" },
      { cmd: "analyze_all", method: "padim_lite", dataset: "/root/samples/PCB-Trace", size: 64, preprocess: "align" },
    ]);
  });

  it("asks Rust for the project root", async () => {
    const invoke = vi.fn().mockResolvedValue("/proj");
    await expect(createEngine(invoke).projectRoot()).resolves.toBe("/proj");
    expect(invoke).toHaveBeenCalledWith("project_root", undefined);
  });

  it("propagates engine errors", async () => {
    const engine = createEngine(vi.fn().mockRejectedValue("Unknown method: x"));
    await expect(engine.analyzeAll("x", "/d", { size: 64, preprocess: "none" })).rejects.toBe("Unknown method: x");
  });
});

describe("openFolder", () => {
  it("asks the engine to open a folder", async () => {
    const invoke = vi.fn().mockResolvedValue([]);
    await createEngine(invoke).openFolder("/data/Screws");
    expect(invoke).toHaveBeenCalledWith("engine_request", { payload: { cmd: "open_folder", path: "/data/Screws" } });
  });
});

describe("environment check", () => {
  it("asks the backend whether Python is ready", async () => {
    const status = { ready: true, problem: null };
    const invoke = vi.fn().mockResolvedValue(status);
    await expect(createEngine(invoke).environment()).resolves.toEqual(status);
    expect(invoke).toHaveBeenCalledWith("environment_check", undefined);
  });

  it("reports a failed check instead of throwing", async () => {
    const s = await createEngine(vi.fn().mockRejectedValue("no such command")).environment();
    expect(s.ready).toBe(false);
    expect(s.problem).toBe("check_failed");
    expect(s.detail).toContain("no such command");
  });
});

describe("engine workers", () => {
  it("asks the backend how many analyses can run at once", async () => {
    const invoke = vi.fn().mockResolvedValue(3);
    await expect(createEngine(invoke).workers()).resolves.toBe(3);
    expect(invoke).toHaveBeenCalledWith("engine_workers", undefined);
  });

  it("falls back to one when the backend cannot tell", async () => {
    await expect(createEngine(vi.fn().mockRejectedValue("no such command")).workers()).resolves.toBe(1);
    await expect(createEngine(vi.fn().mockResolvedValue("x")).workers()).resolves.toBe(1);
    await expect(createEngine(vi.fn().mockResolvedValue(0)).workers()).resolves.toBe(1);
  });
});

describe("training images", () => {
  it("asks the engine for the resized, preprocessed training images", async () => {
    const images = [{ image: "ok_0.png", input_png: "AAA" }];
    const invoke = vi.fn().mockResolvedValue({ images });
    const out = await createEngine(invoke).trainImages("/d", { size: 64, preprocess: "align" });
    expect(out).toEqual(images);
    expect(invoke).toHaveBeenCalledWith("engine_request", {
      payload: { cmd: "train_images", dataset: "/d", size: 64, preprocess: "align" },
    });
  });
});

describe("export", () => {
  it("creates the export folder and returns its path", async () => {
    const invoke = vi.fn().mockResolvedValue("/out/run");
    await expect(createEngine(invoke).exportCreate("/out", "run")).resolves.toBe("/out/run");
    expect(invoke).toHaveBeenCalledWith("export_create", { dir: "/out", name: "run" });
  });

  it("writes files into it and returns how many were written", async () => {
    const invoke = vi.fn().mockResolvedValue(2);
    const files = [
      { path: "a.csv", text: "x" },
      { path: "images/1.png", base64: "eA==" },
    ];
    await expect(createEngine(invoke).exportWrite("/out/run", files)).resolves.toBe(2);
    expect(invoke).toHaveBeenCalledWith("export_write", { folder: "/out/run", files });
  });

  it("discards an unfinished export folder", async () => {
    const invoke = vi.fn().mockResolvedValue(true);
    await expect(createEngine(invoke).exportDiscard("/out/run")).resolves.toBe(true);
    expect(invoke).toHaveBeenCalledWith("export_discard", { folder: "/out/run" });
    await expect(createEngine(vi.fn().mockResolvedValue(false)).exportDiscard("/out/run")).resolves.toBe(false);
  });

  it("shows the export folder in Finder", async () => {
    const invoke = vi.fn().mockResolvedValue(null);
    await createEngine(invoke).exportReveal("/out/run");
    expect(invoke).toHaveBeenCalledWith("export_reveal", { folder: "/out/run" });
  });

  it("passes errors on", async () => {
    await expect(createEngine(vi.fn().mockRejectedValue("not a folder")).exportCreate("/x", "r")).rejects.toBe("not a folder");
  });
});

describe("binary maps", () => {
  const b64 = (bytes: number[]) => btoa(String.fromCharCode(...bytes));

  it("decodes little-endian uint16 maps to 0..1 floats", () => {
    // 0, 65535, 32768 as little-endian uint16
    const m = decodeMap(b64([0, 0, 255, 255, 0, 128]));
    expect(m).toBeInstanceOf(Float32Array);
    expect(Array.from(m)).toEqual([0, 1, expect.closeTo(32768 / 65535, 6)]);
  });

  it("decodes uint8 masks", () => {
    expect(Array.from(decodeMask(b64([0, 1, 1, 0])))).toEqual([0, 1, 1, 0]);
  });

  it("analyzeAll decodes maps, calibration maps and masks", async () => {
    const wire = {
      fit: { method: "m", width: 2, height: 1, calibration_maps: [b64([0, 0, 255, 255])] },
      images: [
        { image: "ng.png", anomaly_map: b64([255, 255, 0, 0]), gt_mask: b64([1, 0]) },
        { image: "ok.png", anomaly_map: b64([0, 0, 0, 0]), gt_mask: null },
      ],
      aspect: 2,
      compares: "nearest",
      normal_png: { "ok_0.png": "png" },
      mean_png: "mean",
      encoding: { map: "u16le-base64", mask: "u8-base64" },
    };
    const r = await createEngine(vi.fn().mockResolvedValue(wire)).analyzeAll("m", "/d", { size: 64, preprocess: "none" });
    expect(Array.from(r.fit.calibration_maps[0])).toEqual([0, 1]);
    expect(Array.from(r.images[0].anomaly_map)).toEqual([1, 0]);
    expect(Array.from(r.images[0].gt_mask!)).toEqual([1, 0]);
    expect(r.images[1].gt_mask).toBeNull();
    expect(r.aspect).toBe(2);
    expect([r.compares, r.normal_png, r.mean_png]).toEqual(["nearest", { "ok_0.png": "png" }, "mean"]);
    expect(r.pixel_auroc).toBeNull(); // older engines send none
    const withPixel = await createEngine(vi.fn().mockResolvedValue({ ...wire, pixel_auroc: 0.91 })).analyzeAll("m", "/d", { size: 64, preprocess: "none" });
    expect(withPixel.pixel_auroc).toBe(0.91);
    // Older engines send no focus and no refine.
    expect(r.images[0].focus_mask).toBeNull();
    expect(r.fit.refine).toBeNull();
  });

  it("decodes the focus the CNN methods narrow their regions to", async () => {
    const refine = { method: "pca_patch", scores: { none: 0.1, pca_patch: 0.8 } };
    const wire = {
      fit: { method: "m", width: 2, height: 1, calibration_maps: [], refine },
      images: [
        { image: "ng.png", anomaly_map: b64([255, 255, 0, 0]), gt_mask: null, focus_mask: b64([0, 1]) },
        { image: "ok.png", anomaly_map: b64([0, 0, 0, 0]), gt_mask: null, focus_mask: null },
      ],
      encoding: { map: "u16le-base64", mask: "u8-base64" },
    };
    const r = await createEngine(vi.fn().mockResolvedValue(wire)).analyzeAll("m", "/d", { size: 64, preprocess: "none" });
    expect(Array.from(r.images[0].focus_mask!)).toEqual([0, 1]);
    expect(r.images[1].focus_mask).toBeNull();
    expect(r.fit.refine).toEqual(refine);
  });

  it("sends the excluded training images and decodes their maps", async () => {
    const wire = {
      fit: {
        method: "m",
        width: 2,
        height: 1,
        calibration_maps: [b64([0, 0, 0, 0])],
        train_names: ["ok_0.png"],
        excluded: ["ok_1.png"],
        excluded_maps: [b64([255, 255, 0, 0])],
      },
      images: [],
      encoding: { map: "u16le-base64", mask: "u8-base64" },
    };
    const invoke = vi.fn().mockResolvedValue(wire);
    const r = await createEngine(invoke).analyzeAll("m", "/d", { size: 64, preprocess: "none", exclude: ["ok_1.png"] });
    expect(invoke.mock.calls[0][1].payload).toEqual({
      cmd: "analyze_all", method: "m", dataset: "/d", size: 64, preprocess: "none", exclude: ["ok_1.png"],
    });
    expect(r.fit.train_names).toEqual(["ok_0.png"]);
    expect(r.fit.excluded).toEqual(["ok_1.png"]);
    expect(Array.from(r.fit.excluded_maps[0])).toEqual([1, 0]);
  });

  it("fills in the training names and exclusions an older engine leaves out", async () => {
    const wire = { fit: { calibration_maps: [b64([0, 0])] }, images: [], encoding: { map: "u16le-base64", mask: "u8-base64" } };
    const r = await createEngine(vi.fn().mockResolvedValue(wire)).analyzeAll("m", "/d", { size: 64, preprocess: "none" });
    expect(r.fit.train_names).toBeNull();
    expect(r.fit.excluded).toEqual([]);
    expect(r.fit.excluded_maps).toEqual([]);
  });

  it("fits without the test images, for an exact what-if", async () => {
    const wire = { method: "m", width: 2, height: 1, calibration_maps: [b64([0, 0, 255, 255])], train_names: ["a"], excluded: ["b"], excluded_maps: [] };
    const invoke = vi.fn().mockResolvedValue(wire);
    const fit = await createEngine(invoke).fit("m", "/d", { size: 64, preprocess: "align", exclude: ["b"] });
    expect(invoke.mock.calls[0][1].payload).toEqual({ cmd: "fit", method: "m", dataset: "/d", size: 64, preprocess: "align", exclude: ["b"] });
    expect(Array.from(fit.calibration_maps[0])).toEqual([0, 1]);
    expect(fit.excluded).toEqual(["b"]);
  });

  it("rejects an unknown encoding", async () => {
    const wire = { fit: { calibration_maps: [] }, images: [], encoding: { map: "f64", mask: "u8-base64" } };
    await expect(createEngine(vi.fn().mockResolvedValue(wire)).analyzeAll("m", "/d", { size: 64, preprocess: "none" })).rejects.toThrow(/encoding/);
  });
});
