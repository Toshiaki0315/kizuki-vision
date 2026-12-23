/** A cache of what is computed from an analysis result under given judging settings. */
import type { AnalysisResult } from "./engine";

/**
 * One value per analysis result, min area and allowed false-positive rate.
 * ResultStore hands out one object per analysis, so a finished analysis adds one
 * value instead of recomputing all of them; dropped results take theirs along.
 */
export class SettingCache<T> {
  private readonly values = new WeakMap<AnalysisResult, Map<string, T>>();

  constructor(private readonly compute: (result: AnalysisResult, minArea: number, allowedFpr: number) => T) {}

  get(result: AnalysisResult, minArea: number, allowedFpr = 0): T {
    let perResult = this.values.get(result);
    if (!perResult) this.values.set(result, (perResult = new Map()));
    const key = `${minArea}:${allowedFpr}`;
    let value = perResult.get(key);
    if (value === undefined) perResult.set(key, (value = this.compute(result, minArea, allowedFpr)));
    return value;
  }
}
