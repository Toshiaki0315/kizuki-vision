/** Slider state for one analysis result: everything here runs without the engine. */
import { autoThreshold, iou, judge, type Judgement, type ScoreMap } from "./analysis";
import type { AnalysisResult, ImageResult } from "./engine";
import { summarize, type Summary } from "./summary";

export interface ImageEvaluation {
  image: ImageResult;
  map: ScoreMap;
  judgement: Judgement;
  iou: number | null;
}

export class Session {
  readonly result: AnalysisResult;
  private readonly normals: ScoreMap[];
  private readonly maps: ScoreMap[];
  private autoCache = new Map<number, number>();
  minArea: number;
  threshold: number;
  auto = true;

  constructor(result: AnalysisResult, minArea: number) {
    this.result = result;
    const { width, height } = result.fit;
    const toMap = (data: ArrayLike<number>): ScoreMap => ({
      width,
      height,
      data: data instanceof Float32Array ? data : Float32Array.from(data),
    });
    this.normals = result.fit.calibration_maps.map(toMap);
    this.maps = result.images.map((im) => toMap(im.anomaly_map));
    this.minArea = clampArea(minArea);
    this.threshold = this.autoThreshold();
  }

  /** Auto threshold for the current min area (recomputed from the held-out normal maps). */
  autoThreshold(): number {
    let v = this.autoCache.get(this.minArea);
    if (v === undefined) {
      v = autoThreshold(this.normals, this.minArea);
      this.autoCache.set(this.minArea, v);
    }
    return v;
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
    const judgement = judge(map, this.threshold, this.minArea);
    return { image, map, judgement, iou: image.gt_mask ? iou(judgement.mask, image.gt_mask) : null };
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
