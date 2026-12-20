/** Checking the normal training images: which ones score far above the others when left out? */

/** Quantile with linear interpolation between sorted values (numpy's default). */
export function quantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

/** Fewer images than this give no outlier line: the quartiles mean little. */
export const MIN_IMAGES_FOR_FENCE = 5;

/** Q3 + 1.5 x IQR, the outlier line of a box plot; null with too few values. */
export function upperFence(scores: number[]): number | null {
  if (scores.length < MIN_IMAGES_FOR_FENCE) return null;
  const q1 = quantile(scores, 0.25);
  const q3 = quantile(scores, 0.75);
  return q3 + 1.5 * (q3 - q1);
}

export interface TrainingRow {
  /** Position in the training set (and in the calibration maps). */
  index: number;
  image: string;
  score: number;
  rank: number;
  /** Above the box-plot outlier line of the training scores. */
  outlier: boolean;
}

/** Training images ranked by their held-out score, highest first. */
export function inspectTraining(names: string[], scores: number[]): TrainingRow[] {
  const fence = upperFence(scores);
  return names
    .map((image, index) => ({ index, image, score: scores[index] }))
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((r, i) => ({ ...r, rank: i + 1, outlier: fence !== null && r.score > fence }));
}
