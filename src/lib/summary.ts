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
}

const rate = (num: number, den: number) => (den === 0 ? null : num / den);

export function summarize(outcomes: Outcome[]): Summary {
  const labelled = outcomes.filter((o) => o.expected !== null);
  const ng = labelled.filter((o) => o.expected === "NG");
  const ok = labelled.filter((o) => o.expected === "OK");
  const ious = outcomes.flatMap((o) => (o.iou === null ? [] : [o.iou]));
  const correct = labelled.filter((o) => o.expected === o.label).length;
  return {
    labelled: labelled.length,
    correct,
    accuracy: rate(correct, labelled.length),
    recall: rate(ng.filter((o) => o.label === "NG").length, ng.length),
    fpr: rate(ok.filter((o) => o.label === "NG").length, ok.length),
    meanIou: ious.length === 0 ? null : ious.reduce((a, b) => a + b, 0) / ious.length,
  };
}
