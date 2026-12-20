/**
 * Checks that combine every analysed method: a training image several good
 * methods find odd, or a test image whose label most of them contradict, is
 * worth a look more than what one method says.
 */
import { upperFence } from "./inspection";

/** AUROC from which a method counts as telling defects apart well. */
export const TRUSTED_AUROC = 0.9;

/**
 * Methods whose verdicts to combine: those with AUROC >= 0.9, or the best three
 * when fewer than two reach it; every method when nothing is labelled. Pixel
 * AUROC (against the ground-truth masks) is used where there is one: a wrong
 * image label hardly moves it, while it costs the very methods that judge that
 * image right their image AUROC.
 */
export function trustedMethods(
  rows: { method: string; imageAuroc: number | null; pixelAuroc?: number | null }[],
  fallback = 3,
): string[] {
  const rated = rows
    .map((r) => ({ method: r.method, auroc: r.pixelAuroc ?? r.imageAuroc }))
    .filter((r): r is { method: string; auroc: number } => r.auroc !== null);
  if (rated.length === 0) return rows.map((r) => r.method);
  const good = rated.filter((r) => r.auroc >= TRUSTED_AUROC);
  if (good.length >= 2) return good.map((r) => r.method);
  return [...rated]
    .sort((a, b) => b.auroc - a.auroc || a.method.localeCompare(b.method))
    .slice(0, fallback)
    .map((r) => r.method);
}

export interface MethodTraining {
  method: string;
  /** Training images in the fit and their held-out scores. */
  names: string[];
  scores: number[];
  /** Left-out training images and their scores by the fitted model. */
  excludedNames: string[];
  excludedScores: number[];
}

export interface TrainingVotes {
  image: string;
  /** Methods for which the image is above the outlier line of the training scores. */
  flaggedBy: string[];
  voters: number;
  /** Mean share of the other training images scoring lower (1 = highest everywhere). */
  meanPercentile: number;
  /** Flagged by at least half of the methods. */
  suspicious: boolean;
  excluded: boolean;
}

/** Share of `others` below `score` (ties count half). */
function percentile(score: number, others: number[]): number {
  if (others.length === 0) return 0;
  let below = 0;
  for (const o of others) below += o < score ? 1 : o === score ? 0.5 : 0;
  return below / others.length;
}

/** Training images ranked by how many methods find them odd, then by their mean percentile. */
export function trainingConsensus(methods: MethodTraining[]): TrainingVotes[] {
  const acc = new Map<string, { flaggedBy: string[]; pct: number[]; excluded: boolean }>();
  const entry = (image: string, excluded: boolean) => {
    let e = acc.get(image);
    if (!e) acc.set(image, (e = { flaggedBy: [], pct: [], excluded }));
    return e;
  };
  for (const m of methods) {
    const fence = upperFence(m.scores);
    const flag = (image: string, score: number, excluded: boolean) => {
      const e = entry(image, excluded);
      if (fence !== null && score > fence) e.flaggedBy.push(m.method);
      return e;
    };
    m.names.forEach((image, i) => {
      const others = m.scores.filter((_, j) => j !== i);
      flag(image, m.scores[i], false).pct.push(percentile(m.scores[i], others));
    });
    m.excludedNames.forEach((image, i) => {
      flag(image, m.excludedScores[i], true).pct.push(percentile(m.excludedScores[i], m.scores));
    });
  }
  const voters = methods.length;
  return [...acc.entries()]
    .map(([image, e]) => ({
      image,
      flaggedBy: e.flaggedBy,
      voters,
      meanPercentile: e.pct.reduce((a, b) => a + b, 0) / Math.max(1, e.pct.length),
      suspicious: e.flaggedBy.length > 0 && e.flaggedBy.length * 2 >= voters,
      excluded: e.excluded,
    }))
    .sort(
      (a, b) =>
        Number(a.excluded) - Number(b.excluded) ||
        b.flaggedBy.length - a.flaggedBy.length ||
        b.meanPercentile - a.meanPercentile ||
        a.image.localeCompare(b.image),
    );
}

export interface MethodVerdicts {
  method: string;
  /** The method's threshold: a score at or above it is NG. */
  threshold: number;
  images: { image: string; expected: "OK" | "NG" | null; score: number }[];
}

export interface LabelVotes {
  image: string;
  /** Position among the test images. */
  index: number;
  expected: "OK" | "NG";
  /** Methods whose verdict contradicts the label. */
  against: string[];
  voters: number;
  /** At least two methods, more than half of them contradicting the label. */
  suspicious: boolean;
}

/** Labelled test images, the ones most methods judge against their label first. */
export function labelConsensus(methods: MethodVerdicts[]): LabelVotes[] {
  if (methods.length === 0) return [];
  const voters = methods.length;
  const rows: LabelVotes[] = [];
  methods[0].images.forEach((im, index) => {
    if (im.expected === null) return;
    const against = methods
      .filter((m) => {
        const score = m.images[index].score;
        return (score >= m.threshold) !== (im.expected === "NG");
      })
      .map((m) => m.method);
    rows.push({
      image: im.image,
      index,
      expected: im.expected,
      against,
      voters,
      suspicious: voters >= 2 && against.length * 2 > voters,
    });
  });
  return rows.sort((a, b) => b.against.length - a.against.length || a.index - b.index);
}
