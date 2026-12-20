/** Which method to use, from the comparison rows: accurate first, then clearly faster. */
import { indistinguishableFromBest, type CompareRow } from "./compare";

/**
 * How much faster per image a method as accurate as the best must be to be
 * recommended instead: a few milliseconds are not worth the best accuracy.
 */
export const MIN_SPEEDUP = 1.5;

/**
 * The most accuracy a faster method may give up. With few test images every
 * interval is wide and "cannot be told apart" covers far weaker methods too.
 */
export const MAX_ACCURACY_LOSS = 0.05;

/**
 * Why the recommended one: `clear` no other comes close; `fastest` the most
 * accurate is also the fastest of those as accurate; `accurate` some are faster
 * but by less than MIN_SPEEDUP; `faster` as accurate and at least MIN_SPEEDUP faster.
 */
export type RecommendReason = "clear" | "fastest" | "accurate" | "faster";

export interface Recommendation {
  /** The method to use. */
  method: string;
  /** Methods the test images cannot tell apart from the most accurate one (the recommended one included), best first. */
  contenders: string[];
  /** The most accurate method. */
  mostAccurate: string;
  /** How many times faster per image the recommended method is than the most accurate one (1 when it is that one). */
  speedup: number;
  reason: RecommendReason;
}

const byAccuracy = (a: CompareRow, b: CompareRow) =>
  b.accuracy! - a.accuracy! || (b.imageAuroc ?? -1) - (a.imageAuroc ?? -1) || a.method.localeCompare(b.method);

/**
 * The most accurate method, unless one whose accuracy interval overlaps its
 * (no real difference with these test images), at most MAX_ACCURACY_LOSS less
 * accurate, is at least MIN_SPEEDUP times faster per image: then the fastest
 * such one (ties to the higher image AUROC).
 * Null with fewer than two labelled methods.
 */
export function recommend(rows: CompareRow[]): Recommendation | null {
  const rated = rows.filter((r) => r.accuracy !== null && r.ci.accuracy !== null);
  if (rated.length < 2) return null;
  const tied = indistinguishableFromBest(rated, "accuracy");
  const contenders = rated.filter((r) => tied.has(r.method)).sort(byAccuracy);
  const best = contenders[0];
  const close = contenders.filter((r) => best.accuracy! - r.accuracy! <= MAX_ACCURACY_LOSS + 1e-9);
  const fastest = [...close].sort(
    (a, b) => a.inferMs - b.inferMs || (b.imageAuroc ?? -1) - (a.imageAuroc ?? -1) || byAccuracy(a, b),
  )[0];
  const gain = fastest.inferMs > 0 ? best.inferMs / fastest.inferMs : 1;
  const faster = fastest !== best && gain >= MIN_SPEEDUP;
  const chosen = faster ? fastest : best;
  const reason: RecommendReason =
    contenders.length === 1
      ? "clear"
      : faster
        ? "faster"
        : contenders.every((r) => best.inferMs <= r.inferMs)
          ? "fastest"
          : "accurate";
  return {
    method: chosen.method,
    contenders: contenders.map((r) => r.method),
    mostAccurate: best.method,
    speedup: faster ? gain : 1,
    reason,
  };
}
