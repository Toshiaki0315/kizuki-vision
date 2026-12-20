/** Dataset-level numbers for the current threshold settings. */

export interface Outcome {
  expected: "OK" | "NG" | null;
  label: "OK" | "NG";
  /** IoU with the ground-truth mask, when one exists. */
  iou: number | null;
}

export interface Summary {
  labelled: number;
  correct: number;
  accuracy: number | null;
  recall: number | null;
  fpr: number | null;
  meanIou: number | null;
  /** 95% Wilson intervals of the three rates: what the few test images allow them to be. */
  accuracyCi: Interval | null;
  recallCi: Interval | null;
  fprCi: Interval | null;
}

export type Interval = [number, number];

/**
 * 95% Wilson score interval of the rate k / n. Unlike "rate ± 1.96 SE" it stays
 * inside [0, 1] and says something at 0% and 100% (10 of 10 still allows 72%).
 */
export function wilson(k: number, n: number, z = 1.959964): Interval | null {
  if (n === 0) return null;
  const p = k / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;
  return [k === 0 ? 0 : Math.max(0, center - half), k === n ? 1 : Math.min(1, center + half)];
}

/** Whether two intervals share a value: then the two rates may well be equal. */
export function overlaps(a: Interval, b: Interval): boolean {
  return a[0] <= b[1] && b[0] <= a[1];
}

const rate = (num: number, den: number) => (den === 0 ? null : num / den);

export function summarize(outcomes: Outcome[]): Summary {
  const labelled = outcomes.filter((o) => o.expected !== null);
  const ng = labelled.filter((o) => o.expected === "NG");
  const ok = labelled.filter((o) => o.expected === "OK");
  const ious = outcomes.flatMap((o) => (o.iou === null ? [] : [o.iou]));
  const correct = labelled.filter((o) => o.expected === o.label).length;
  const found = ng.filter((o) => o.label === "NG").length;
  const falseAlarms = ok.filter((o) => o.label === "NG").length;
  return {
    labelled: labelled.length,
    correct,
    accuracy: rate(correct, labelled.length),
    recall: rate(found, ng.length),
    fpr: rate(falseAlarms, ok.length),
    meanIou: ious.length === 0 ? null : ious.reduce((a, b) => a + b, 0) / ious.length,
    accuracyCi: wilson(correct, labelled.length),
    recallCi: wilson(found, ng.length),
    fprCi: wilson(falseAlarms, ok.length),
  };
}
