/** Method comparison: every method scored on one dataset with its own auto threshold. */
import type { AnalysisResult } from "./engine";
import { Session } from "./session";

export interface CompareRow {
  method: string;
  autoThreshold: number;
  /** Threshold-free ranking quality of the per-image max score (like methods/compare.py). */
  imageAuroc: number | null;
  /** Pixel AUROC against the ground-truth masks, from the engine (null without masks). */
  pixelAuroc: number | null;
  accuracy: number | null;
  recall: number | null;
  fpr: number | null;
  meanIou: number | null;
  fitMs: number;
  /** Mean inference time per image. */
  inferMs: number;
}

export type SortKey = Exclude<keyof CompareRow, "method">;
export type SortDir = "asc" | "desc";

/** Area under the ROC curve with ties counted half, rounded to 4 decimals; null with one class only. */
export function auroc(labels: boolean[], scores: number[]): number | null {
  const pos = scores.filter((_, i) => labels[i]);
  const neg = scores.filter((_, i) => !labels[i]);
  if (pos.length === 0 || neg.length === 0) return null;
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return Math.round((wins / (pos.length * neg.length)) * 1e4) / 1e4;
}

export function compareRow(result: AnalysisResult, minArea: number, allowedFpr = 0): CompareRow {
  const session = new Session(result, minArea, allowedFpr);
  const evals = session.evaluateAll();
  const labelled = evals.filter((e) => e.image.expected !== null);
  const summary = session.summary();
  const n = result.images.length;
  return {
    method: result.fit.method,
    autoThreshold: session.threshold,
    imageAuroc: auroc(
      labelled.map((e) => e.image.expected === "NG"),
      labelled.map((e) => e.judgement.maxScore),
    ),
    pixelAuroc: result.pixel_auroc ?? null,
    accuracy: summary.accuracy,
    recall: summary.recall,
    fpr: summary.fpr,
    meanIou: summary.meanIou,
    fitMs: result.fit.fit_ms,
    inferMs: n === 0 ? 0 : result.images.reduce((s, im) => s + im.inference_ms, 0) / n,
  };
}

/** Sorted copy; missing values always go last, ties by method id. */
export function sortRows(rows: CompareRow[], key: SortKey, dir: SortDir): CompareRow[] {
  const sign = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = a[key];
    const y = b[key];
    if (x === null || y === null) {
      if (x !== y) return x === null ? 1 : -1;
    } else if (x !== y) return (x - y) * sign;
    return a.method.localeCompare(b.method);
  });
}

/**
 * Rows per analysis result, min area and allowed false-positive rate. ResultStore hands out one object per
 * (method, dataset, resolution), so a finished analysis adds one row instead of
 * recomputing the whole table.
 */
export class CompareRowCache {
  private readonly rows = new WeakMap<AnalysisResult, Map<string, CompareRow>>();

  constructor(
    private readonly compute: (result: AnalysisResult, minArea: number, allowedFpr: number) => CompareRow = compareRow,
  ) {}

  get(result: AnalysisResult, minArea: number, allowedFpr = 0): CompareRow {
    let perResult = this.rows.get(result);
    if (!perResult) this.rows.set(result, (perResult = new Map()));
    const key = `${minArea}:${allowedFpr}`;
    let row = perResult.get(key);
    if (!row) perResult.set(key, (row = this.compute(result, minArea, allowedFpr)));
    return row;
  }
}
