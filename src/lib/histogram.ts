/** Histogram of per-image scores for the score-distribution chart. */

export interface Histogram<G extends string> {
  /** bins + 1 bin edges from 0 to 1. */
  edges: number[];
  counts: Record<G, number[]>;
  /** Highest count of any bin in any group (0 when empty). */
  max: number;
}

/** Equal-width bins over [0, 1]; values outside are clamped into the end bins. */
export function scoreHistogram<G extends string>(groups: Record<G, number[]>, bins = 20): Histogram<G> {
  const edges = Array.from({ length: bins + 1 }, (_, i) => i / bins);
  const counts = {} as Record<G, number[]>;
  let max = 0;
  for (const g of Object.keys(groups) as G[]) {
    const c = new Array<number>(bins).fill(0);
    for (const v of groups[g]) {
      const i = Math.min(bins - 1, Math.max(0, Math.floor(v * bins)));
      c[i]++;
    }
    counts[g] = c;
    max = Math.max(max, ...c);
  }
  return { edges, counts, max };
}

/** Threshold for a click at `x` on a plot whose [0, 1] axis starts at `left` and is `width` wide. */
export function thresholdFromX(x: number, left: number, width: number): number {
  const v = Math.min(1, Math.max(0, (x - left) / width));
  return Math.round(v * 1000) / 1000;
}
