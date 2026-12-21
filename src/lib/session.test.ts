import { describe, expect, it } from "vitest";
import type { AnalysisResult } from "./engine";
import { Session, SessionCache } from "./session";

// 4x4 maps: "ng" has a 2x2 hot square, "ok" is flat. Normals are flat 0.2, the second with
// one hot pixel; 22 of them, more than SMALL_CALIBRATION, so no fitted bound lifts the
// auto threshold above the highest normal region (analysis.test.ts covers that).
const NORMALS = 22;
const W = 4;
const flat = (v: number) => Array(16).fill(v);
const ngMap = flat(0.1);
[5, 6, 9, 10].forEach((i) => (ngMap[i] = 0.8));
const gt = Array(16).fill(0);
[5, 6, 9].forEach((i) => (gt[i] = 1));
const hot = flat(0.2);
hot[0] = 0.6;

const result: AnalysisResult = {
  fit: {
    method: "m",
    width: W,
    height: W,
    auto_threshold: 0.600001,
    calibration: { strategy: "loo", folds: 2, n_images: 2, min_area: 20 },
    calibration_maps: [flat(0.2), hot, ...Array.from({ length: NORMALS - 2 }, () => flat(0.2))],
    train_names: null,
    excluded: [],
    excluded_maps: [],
    fit_ms: 12,
    cached: false,
  },
  images: [
    { image: "ng_0.png", expected: "NG", input_png: "", anomaly_map: ngMap, gt_mask: gt, inference_ms: 1 },
    { image: "ok_0.png", expected: "OK", input_png: "", anomaly_map: flat(0.3), gt_mask: null, inference_ms: 2 },
    { image: "x.png", expected: null, input_png: "", anomaly_map: flat(0.7), gt_mask: null, inference_ms: 3 },
  ],
};

describe("Session", () => {
  it("starts in auto mode with the auto threshold for the min area", () => {
    const s = new Session(result, 1);
    expect(s.auto).toBe(true);
    expect(s.threshold).toBeCloseTo(0.600001, 6);
    s.setMinArea(2);
    expect(s.threshold).toBeCloseTo(0.200001, 6); // the single hot pixel no longer counts
  });

  it("leaves auto mode when the threshold is set by hand and can go back", () => {
    const s = new Session(result, 2);
    s.setThreshold(0.5);
    expect(s.auto).toBe(false);
    s.setMinArea(1);
    expect(s.threshold).toBe(0.5);
    s.useAuto();
    expect(s.auto).toBe(true);
    expect(s.threshold).toBeCloseTo(0.600001, 6);
  });

  it("judges each image with the current settings, with IoU when a mask exists", () => {
    const s = new Session(result, 2);
    s.setThreshold(0.5);
    const [ng, ok, unlabeled] = s.evaluateAll();
    expect(ng.judgement.label).toBe("NG");
    expect(ng.judgement.defectArea).toBe(4);
    expect(ng.iou).toBeCloseTo(3 / 4);
    expect(ok.judgement.label).toBe("OK");
    expect(ok.iou).toBeNull();
    expect(unlabeled.judgement.label).toBe("NG");
  });

  it("measures IoU on NG images only, as methods/compare.py does", () => {
    // A blank mask on an OK image (some datasets ship one per image) must not count as a perfect 1.
    const blank = Array(16).fill(0);
    const masked: AnalysisResult = {
      ...result,
      images: [
        result.images[0],
        { ...result.images[1], gt_mask: blank },
        { ...result.images[2], gt_mask: blank },
        { ...result.images[0], image: "ng_1.png", anomaly_map: flat(0.1), gt_mask: blank },
      ],
    };
    const s = new Session(masked, 2);
    s.setThreshold(0.5);
    const [ng, ok, unlabeled, nothing] = s.evaluateAll();
    expect(ng.iou).toBeCloseTo(3 / 4);
    expect(ok.iou).toBeNull();
    expect(unlabeled.iou).toBeNull();
    expect(nothing.iou).toBeNull(); // neither a mask pixel nor a detected one
    expect(s.summary().meanIou).toBeCloseTo(3 / 4);
  });

  it("narrows each region to the image's focus, for the views and the IoU", () => {
    const focus = new Uint8Array(16);
    [5, 6, 9].forEach((i) => (focus[i] = 1)); // exactly the ground truth
    const images = result.images.map((im, i) => (i === 0 ? { ...im, focus_mask: focus } : im));
    const s = new Session({ ...result, images }, 2);
    s.setThreshold(0.5);
    const [ng] = s.evaluateAll();
    expect(ng.judgement.defectArea).toBe(3);
    expect(ng.iou).toBe(1);
    s.setMinArea(4); // the region as found (4 px) still decides the verdict
    expect(s.evaluate(0).judgement.label).toBe("NG");
  });

  it("summarizes the dataset and reacts to min area", () => {
    const s = new Session(result, 2);
    s.setThreshold(0.5);
    expect(s.summary()).toMatchObject({ labelled: 2, accuracy: 1, recall: 1, fpr: 0 });
    s.setMinArea(5);
    expect(s.summary()).toMatchObject({ accuracy: 0.5, recall: 0, fpr: 0 });
  });

  it("clamps settings to valid ranges", () => {
    const s = new Session(result, 2);
    s.setThreshold(5);
    expect(s.threshold).toBe(1);
    s.setMinArea(0);
    expect(s.minArea).toBe(1);
    s.setMinArea(2.7);
    expect(s.minArea).toBe(3);
  });

  it("gives each image the score that decides OK / NG at any threshold", () => {
    const s = new Session(result, 2);
    const scores = s.imageScores();
    expect(scores.map((x) => x.image)).toEqual(["ng_0.png", "ok_0.png", "x.png"]);
    expect(scores.map((x) => x.expected)).toEqual(["NG", "OK", null]);
    expect(scores.map((x) => +x.score.toFixed(6))).toEqual([0.8, 0.3, 0.7]);
    for (const t of [0.05, 0.3, 0.31, 0.69, 0.7, 0.75, 0.8, 0.81]) {
      s.setThreshold(t);
      const labels = s.evaluateAll().map((e) => e.judgement.label);
      expect(labels, `threshold ${t}`).toEqual(scores.map((x) => (x.score >= t ? "NG" : "OK")));
    }
  });

  it("scores the held-out normals the auto threshold comes from", () => {
    const s = new Session(result, 1);
    expect(s.calibrationScores().map((v) => +v.toFixed(6)).slice(0, 3)).toEqual([0.2, 0.6, 0.2]);
    expect(Math.max(...s.calibrationScores())).toBeCloseTo(s.autoThreshold(), 5);
    s.setMinArea(2);
    expect(new Set(s.calibrationScores().map((v) => +v.toFixed(6)))).toEqual(new Set([0.2]));
  });

  it("lowers the auto threshold when some normals may be NG", () => {
    const s = new Session(result, 1);
    expect(s.allowedFpr).toBe(0);
    expect(s.threshold).toBeCloseTo(0.600001, 6);
    s.setAllowedFpr(0.5); // half the normals may be NG: a flat 0.2 one decides
    expect(s.threshold).toBeCloseTo(0.200001, 6);
    s.setThreshold(0.4);
    s.setAllowedFpr(0);
    expect(s.threshold).toBe(0.4); // a manual threshold stays
    expect(s.autoThreshold()).toBeCloseTo(0.600001, 6);
    expect(new Session(result, 1, 0.5).threshold).toBeCloseTo(0.200001, 6);
  });

  it("estimates the auto threshold without one training image", () => {
    const s = new Session(result, 1);
    expect(s.autoThreshold()).toBeCloseTo(0.600001, 6); // set by the normal with the hot pixel
    expect(s.autoThresholdWithout(1)).toBeCloseTo(0.200001, 6);
    expect(s.autoThresholdWithout(0)).toBeCloseTo(0.600001, 6);
    s.setAllowedFpr(0.046);
    expect(s.autoThreshold()).toBeCloseTo(0.200001, 6); // floor(0.046 * 22) = 1 may be NG
    expect(s.autoThresholdWithout(0)).toBeCloseTo(0.600001, 6); // floor(0.046 * 21) = 0 may be NG
  });

  it("judges a training image's held-out map with the current settings", () => {
    const s = new Session(result, 1);
    s.setThreshold(0.5);
    const hotNormal = s.judgeTraining(1);
    expect(hotNormal.label).toBe("NG"); // the single hot pixel counts with min area 1
    expect(hotNormal.defectArea).toBe(1);
    expect(s.judgeTraining(0).label).toBe("OK");
    s.setMinArea(2);
    expect(s.judgeTraining(1).label).toBe("OK");
  });

  it("knows how many training images were scored", () => {
    expect(new Session(result, 1).trainingCount).toBe(NORMALS);
  });

  it("scores and judges the left-out training images apart from the fit's own", () => {
    const left = flat(0.1);
    [0, 1, 4, 5].forEach((i) => (left[i] = 0.9));
    const r = { ...result, fit: { ...result.fit, excluded: ["bad.png"], excluded_maps: [left] } };
    const s = new Session(r, 1);
    expect(s.trainingCount).toBe(NORMALS);
    expect(s.excludedScores()[0]).toBeCloseTo(0.9, 6); // maps are float32
    s.setThreshold(0.5);
    expect(s.judgeTraining(0, true).label).toBe("NG");
    expect(s.judgeTraining(0, true).defectArea).toBe(4);
    expect(s.trainingMap(0, true).data[0]).toBeCloseTo(0.9, 6);
    s.setMinArea(5);
    expect(s.excludedScores()[0]).toBeLessThan(0.5); // no region of 5 px
  });

  it("knows whether a training image sets the auto threshold", () => {
    const s = new Session(result, 1);
    expect(s.setsAutoThreshold(1)).toBe(true); // the hot pixel
    expect(s.setsAutoThreshold(0)).toBe(false);
    s.setAllowedFpr(0.5); // half may be NG: a flat one sets it now
    expect(s.setsAutoThreshold(1)).toBe(false);
  });

  it("names one image as setting the auto threshold when few images spread it", () => {
    // Ten images: the fitted bound moves with every high score, but one moves it most.
    const values = [0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.2, 0.21, 0.22];
    const s = new Session({ ...result, fit: { ...result.fit, calibration_maps: values.map(flat) } }, 1);
    const lowers = values.filter((_, i) => s.autoThresholdWithout(i) < s.autoThreshold() - 1e-9);
    expect(lowers.length).toBeGreaterThan(1);
    expect(values.filter((_, i) => s.setsAutoThreshold(i))).toEqual([0.22]);
  });

  it("computes the auto threshold of another fit with its own settings", () => {
    const s = new Session(result, 1);
    const other = { ...result.fit, calibration_maps: [flat(0.3), ...Array.from({ length: 20 }, () => flat(0.1))] };
    expect(s.autoThresholdOf(other)).toBeCloseTo(0.300001, 6);
    s.setMinArea(17); // no region that big: the floor
    expect(s.autoThresholdOf(other)).toBeCloseTo(0.05, 6);
  });
});

describe("SessionCache", () => {
  it("keeps one auto-threshold session per result and settings", () => {
    const cache = new SessionCache();
    const a = cache.get(result, 1, 0);
    expect(cache.get(result, 1, 0)).toBe(a);
    expect(cache.get(result, 2, 0)).not.toBe(a);
    expect(cache.get(result, 1, 0.5)).not.toBe(a);
    expect(a.auto).toBe(true);
    expect(cache.get({ ...result }, 1, 0)).not.toBe(a);
  });
});
