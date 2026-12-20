/** Result export: CSV tables of the current analysis, built without the DOM. */
import type { LabelVotes, TrainingVotes } from "./consensus";
import type { TrainingRow } from "./inspection";
import type { CompareRow } from "./compare";
import type { Preprocess } from "./engine";
import type { MessageKey } from "./i18n";
import { OUTCOME_KEYS, outcome } from "./outcome";
import { preprocessLabelKey } from "./preprocess";
import type { Session } from "./session";

export type Cell = string | number | null;
type Tr = (key: MessageKey) => string;

/** One CSV cell. Text that a spreadsheet would run as a formula gets a leading quote. */
export function csvCell(v: Cell): string {
  if (v === null) return "";
  if (typeof v === "number") return String(v);
  const text = /^[=+\-@\t\r]/.test(v) ? `'${v}` : v;
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** UTF-8 CSV with a BOM (so Excel detects the encoding) and CRLF line ends. */
export function toCsv(rows: Cell[][]): string {
  return "\uFEFF" + rows.map((r) => r.map(csvCell).join(",") + "\r\n").join("");
}

const round = (v: number | null, digits = 4): number | null =>
  v === null || Number.isNaN(v) ? null : Math.round(v * 10 ** digits) / 10 ** digits;

/** A single path component safe on macOS and Windows. */
export function safeName(name: string): string {
  const s = name
    .replace(/[\\/:*?"<>|\x00-\x1f]/g, "_")
    .trim()
    .replace(/^\./, "_");
  return s === "" ? "_" : s;
}

const two = (n: number) => String(n).padStart(2, "0");

/** Local time as YYYYMMDD-HHMMSS. */
export function stamp(d: Date): string {
  return `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}`;
}

export function exportFolderName(dataset: string, method: string, at: Date): string {
  return safeName(`${dataset}_${method}_${stamp(at)}`);
}

/** `images/<n>_<name>.png`, numbered in list order with enough digits to sort. */
export function imageFileName(index: number, image: string, total: number): string {
  const digits = Math.max(3, String(total).length);
  const stem = image.replace(/\.[^./\\]+$/, "");
  return `images/${String(index + 1).padStart(digits, "0")}_${safeName(stem)}.png`;
}

/** Per-image results with the session's current threshold and min area. */
export function imageTable(session: Session, tr: Tr): Cell[][] {
  const scores = session.imageScores();
  const head: MessageKey[] = [
    "imageHeader",
    "expected",
    "verdictHeader",
    "outcomeHeader",
    "exportScore",
    "maxScore",
    "regions",
    "exportArea",
    "iou",
    "exportInferMs",
  ];
  const rows = session.evaluateAll().map((e, i): Cell[] => {
    const o = outcome(e.image.expected, e.judgement.label);
    return [
      e.image.image,
      e.image.expected,
      e.judgement.label,
      o === null ? null : tr(OUTCOME_KEYS[o]),
      round(scores[i].score),
      round(e.judgement.maxScore),
      e.judgement.bboxes.length,
      e.judgement.defectArea,
      round(e.iou),
      round(e.image.inference_ms, 2),
    ];
  });
  return [head.map(tr), ...rows];
}

/** The comparison table, one row per analysed method. */
export function comparisonTable(rows: CompareRow[], methodName: (id: string) => string, tr: Tr): Cell[][] {
  const head: MessageKey[] = [
    "method",
    "exportMethodId",
    "colAuroc",
    "colPixelAuroc",
    "colAccuracy",
    "exportAccuracyLow",
    "exportAccuracyHigh",
    "colRecall",
    "exportRecallLow",
    "exportRecallHigh",
    "colFpr",
    "exportFprLow",
    "exportFprHigh",
    "colIou",
    "autoThreshold",
    "exportFitMs",
    "exportInferMs",
  ];
  return [
    head.map(tr),
    ...rows.map((r): Cell[] => [
      methodName(r.method),
      r.method,
      round(r.imageAuroc),
      round(r.pixelAuroc),
      round(r.accuracy),
      round(r.ci.accuracy?.[0] ?? null),
      round(r.ci.accuracy?.[1] ?? null),
      round(r.recall),
      round(r.ci.recall?.[0] ?? null),
      round(r.ci.recall?.[1] ?? null),
      round(r.fpr),
      round(r.ci.fpr?.[0] ?? null),
      round(r.ci.fpr?.[1] ?? null),
      round(r.meanIou),
      round(r.autoThreshold),
      round(r.fitMs, 1),
      round(r.inferMs, 2),
    ]),
  ];
}

export interface ExportSettings {
  dataset: string;
  datasetPath: string;
  method: string;
  methodId: string;
  size: number;
  preprocess: Preprocess;
  session: Session;
  exportedAt: Date;
}

/** The settings behind the exported numbers, as name / value rows. */
export function settingsTable(s: ExportSettings, tr: Tr): Cell[][] {
  const d = s.exportedAt;
  const when = `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
  const rows: [MessageKey, Cell][] = [
    ["dataset", s.dataset],
    ["exportFolder", s.datasetPath],
    ["method", s.method],
    ["exportMethodId", s.methodId],
    ["exportSize", s.size],
    ["preprocess", tr(preprocessLabelKey(s.preprocess))],
    ["threshold", round(s.session.threshold)],
    ["exportThresholdMode", tr(s.session.auto ? "exportAuto" : "exportManual")],
    ["allowedFpr", s.session.allowedFpr],
    ["minArea", s.session.minArea],
    ["exportExcluded", s.session.result.fit.excluded.join("; ")],
    ["exportedAt", when],
  ];
  return [[tr("exportSetting"), tr("exportValue")], ...rows.map(([k, v]): Cell[] => [tr(k), v])];
}

const yesNo = (v: boolean, tr: Tr) => tr(v ? "yes" : "no");

/**
 * The training-image check: this method's held-out score, rank and outlier flag
 * per training image, plus every method's tally when there is one.
 */
export function trainingCheckTable(
  rows: TrainingRow[],
  votes: TrainingVotes[] | null,
  methodName: (id: string) => string,
  tr: Tr,
): Cell[][] {
  const head: MessageKey[] = [
    "imageHeader",
    "trainScoreHeader",
    "trainRank",
    "exportOutlier",
    "exportExcludedCol",
    "exportVotes",
    "exportVoters",
    "exportSuspicious",
    "consensusFlaggedBy",
  ];
  const byImage = new Map((votes ?? []).map((v) => [v.image, v]));
  return [
    head.map(tr),
    ...rows.map((r): Cell[] => {
      const v = byImage.get(r.image);
      return [
        r.image,
        round(r.score),
        r.rank,
        yesNo(r.outlier, tr),
        yesNo(r.excluded, tr),
        v ? v.flaggedBy.length : null,
        v ? v.voters : null,
        v ? yesNo(v.suspicious, tr) : null,
        v ? v.flaggedBy.map(methodName).join("; ") : "",
      ];
    }),
  ];
}

/** The label check: each labelled test image and the methods that contradict its label. */
export function labelCheckTable(votes: LabelVotes[], methodName: (id: string) => string, tr: Tr): Cell[][] {
  const head: MessageKey[] = ["imageHeader", "labelHeader", "exportAgainstCount", "exportVoters", "exportSuspicious", "labelAgainst"];
  return [
    head.map(tr),
    ...votes.map((v): Cell[] => [
      v.image,
      v.expected,
      v.against.length,
      v.voters,
      yesNo(v.suspicious, tr),
      v.against.map(methodName).join("; "),
    ]),
  ];
}
