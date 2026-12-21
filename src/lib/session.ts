/** Slider state for one analysis result: everything here runs without the engine. */
import { autoThreshold, iou, judge, regionScore, thresholdFromScores, type Judgement, type ScoreMap } from "./analysis";
import type { AnalysisResult, FitResult, ImageResult } from "./engine";
import { summarize, type Summary } from "./summary";

export interface ImageEvaluation {
  image: ImageResult;
  map: ScoreMap;
  judgement: Judgement;
  iou: number | null;
}

/** An image's decision score: it is NG exactly when `score >= threshold` (for the current min area). */
export interface ImageScore {
  image: string;
  expected: "OK" | "NG" | null;
  score: number;
}

export class Session {
  readonly result: AnalysisResult;
  private readonly normals: ScoreMap[];
  /** Training images left out of the fit, scored by the fitted model. */
  private readonly excluded: ScoreMap[];
  private readonly maps: ScoreMap[];
  private autoCache = new Map<string, number>();
  private scoreCache = new Map<number, number[]>();
  private calibrationCache = new Map<number, number[]>();
  minArea: number;
  /** Share of the held-out normals the auto threshold may judge NG. */
  allowedFpr: number;
  threshold: number;
  auto = true;

  constructor(result: AnalysisResult, minArea: number, allowedFpr = 0) {
    this.result = result;
    const { width, height } = result.fit;
    const toMap = (data: ArrayLike<number>): ScoreMap => ({
      width,
      height,
      data: data instanceof Float32Array ? data : Float32Array.from(data),
    });
    this.normals = result.fit.calibration_maps.map(toMap);
    this.excluded = (result.fit.excluded_maps ?? []).map(toMap);
    this.maps = result.images.map((im) => toMap(im.anomaly_map));
    this.minArea = clampArea(minArea);
    this.allowedFpr = allowedFpr;
    this.threshold = this.autoThreshold();
  }

  /** Auto threshold for the current min area and allowed rate (from the held-out normal maps). */
  autoThreshold(): number {
    const key = `${this.minArea}:${this.allowedFpr}`;
    let v = this.autoCache.get(key);
    if (v === undefined) {
      v = autoThreshold(this.normals, this.minArea, this.allowedFpr);
      this.autoCache.set(key, v);
    }
    return v;
  }

  /** Number of training images with a held-out map. */
  get trainingCount(): number {
    return this.normals.length;
  }

  /**
   * Verdict on training image `index`'s held-out map with the current threshold
   * and min area (`excluded`: the `index`-th image left out of the fit).
   */
  judgeTraining(index: number, excluded = false): Judgement {
    return judge(this.trainingMap(index, excluded), this.threshold, this.minArea);
  }

  /** Held-out map of training image `index` (`excluded`: of the `index`-th left-out image). */
  trainingMap(index: number, excluded = false): ScoreMap {
    return (excluded ? this.excluded : this.normals)[index];
  }

  /** Region scores of the left-out training images for the current min area. */
  excludedScores(): number[] {
    return this.excluded.map((m) => regionScore(m, this.minArea));
  }

  /**
   * Whether training image `index` sets the auto threshold: leaving it out (with
   * nothing refit) would lower it, and no other image would lower it more. With few
   * images the threshold also follows the spread of the scores, so several lower it
   * a little. Exact for the current maps, unlike the value after.
   */
  setsAutoThreshold(index: number): boolean {
    const without = this.autoThresholdWithout(index);
    if (without >= this.autoThreshold() - 1e-9) return false;
    return this.normals.every((_, i) => without <= this.autoThresholdWithout(i) + 1e-9);
  }

  /** Auto threshold of another fit's held-out maps with this session's min area and allowed rate. */
  autoThresholdOf(fit: FitResult): number {
    const { width, height } = fit;
    const maps = fit.calibration_maps.map((data) => ({ width, height, data }));
    return autoThreshold(maps, this.minArea, this.allowedFpr);
  }

  /**
   * Auto threshold if training image `index` were left out (an estimate: the
   * other images' held-out maps are kept as they are, nothing is refit).
   */
  autoThresholdWithout(index: number): number {
    return thresholdFromScores(
      this.calibrationScores().filter((_, i) => i !== index),
      this.allowedFpr,
    );
  }

  setAllowedFpr(value: number): void {
    this.allowedFpr = value;
    if (this.auto) this.threshold = this.autoThreshold();
  }

  /** Region score of every analysed image for the current min area. */
  imageScores(): ImageScore[] {
    let scores = this.scoreCache.get(this.minArea);
    if (!scores) {
      scores = this.maps.map((m) => regionScore(m, this.minArea));
      this.scoreCache.set(this.minArea, scores);
    }
    return this.result.images.map((im, i) => ({ image: im.image, expected: im.expected, score: scores[i] }));
  }

  /** Region score of every held-out normal map; the auto threshold sits just above the highest. */
  calibrationScores(): number[] {
    let scores = this.calibrationCache.get(this.minArea);
    if (!scores) {
      scores = this.normals.map((m) => regionScore(m, this.minArea));
      this.calibrationCache.set(this.minArea, scores);
    }
    return scores;
  }

  setThreshold(value: number): void {
    this.threshold = Math.min(1, Math.max(0, value));
    this.auto = false;
  }

  setMinArea(value: number): void {
    this.minArea = clampArea(value);
    if (this.auto) this.threshold = this.autoThreshold();
  }

  useAuto(): void {
    this.auto = true;
    this.threshold = this.autoThreshold();
  }

  evaluate(index: number): ImageEvaluation {
    const image = this.result.images[index];
    const map = this.maps[index];
    const judgement = judge(map, this.threshold, this.minArea, image.focus_mask ?? null);
    // NG images only, like methods/compare.py: a blank mask on an OK image is not a perfect match.
    const measured = image.expected === "NG" && image.gt_mask ? iou(judgement.mask, image.gt_mask) : null;
    return { image, map, judgement, iou: measured };
  }

  evaluateAll(): ImageEvaluation[] {
    return this.result.images.map((_, i) => this.evaluate(i));
  }

  summary(): Summary {
    return summarize(
      this.evaluateAll().map((e) => ({ expected: e.image.expected, label: e.judgement.label, iou: e.iou })),
    );
  }
}

function clampArea(value: number): number {
  return Math.max(1, Math.round(value));
}

/** Auto-threshold sessions of analysis results (all methods' checks), one per result and settings. */
export class SessionCache {
  private readonly sessions = new WeakMap<AnalysisResult, Map<string, Session>>();

  get(result: AnalysisResult, minArea: number, allowedFpr: number): Session {
    let perResult = this.sessions.get(result);
    if (!perResult) this.sessions.set(result, (perResult = new Map()));
    const key = `${minArea}:${allowedFpr}`;
    let s = perResult.get(key);
    if (!s) perResult.set(key, (s = new Session(result, minArea, allowedFpr)));
    return s;
  }
}
