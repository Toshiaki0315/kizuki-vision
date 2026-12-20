/** Which method to use, from the comparison rows: accurate first, then fast. */
import { indistinguishableFromBest, type CompareRow } from "./compare";

export interface Recommendation {
  /** The method to use. */
  method: string;
  /** Methods the test images cannot tell apart from the most accurate one (the recommended one included), best first. */
  contenders: string[];
  /** The most accurate method (the recommended one unless a tied one is faster). */
  mostAccurate: string;
  /** How many times faster per image the recommended method is than the most accurate one (1 when it is that one). */
  speedup: number;
}

const byAccuracy = (a: CompareRow, b: CompareRow) =>
  b.accuracy! - a.accuracy! || (b.imageAuroc ?? -1) - (a.imageAuroc ?? -1) || a.method.localeCompare(b.method);

/**
 * Among the methods whose accuracy interval overlaps the most accurate one's
 * (no real difference with these test images), the fastest per image; ties go
 * to the higher image AUROC. Null with fewer than two labelled methods.
 */
export function recommend(rows: CompareRow[]): Recommendation | null {
  const rated = rows.filter((r) => r.accuracy !== null && r.ci.accuracy !== null);
  if (rated.length < 2) return null;
  const tied = indistinguishableFromBest(rated, "accuracy");
  const contenders = rated.filter((r) => tied.has(r.method)).sort(byAccuracy);
  const best = contenders[0];
  const chosen = [...contenders].sort(
    (a, b) => a.inferMs - b.inferMs || (b.imageAuroc ?? -1) - (a.imageAuroc ?? -1) || byAccuracy(a, b),
  )[0];
  return {
    method: chosen.method,
    contenders: contenders.map((r) => r.method),
    mostAccurate: best.method,
    speedup: chosen.inferMs > 0 ? best.inferMs / chosen.inferMs : 1,
  };
}
