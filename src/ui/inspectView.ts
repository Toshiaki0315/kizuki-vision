/** What the inspection tab says about a test image and the dataset: the numbers, and the normal images compared with. */
import type { Lang } from "../lib/i18n";
import type { ImageEvaluation, Session } from "../lib/session";
import { fmt, h, pct } from "./dom";
import { decodePng, drawInput, drawPlace, VIEW_SIZE } from "./draw";
import { metricRow, withCi, type Tr } from "./parts";

/** The numbers of the test image `ev`. */
export function testMetrics(t: Tr, s: Session, ev: ImageEvaluation): HTMLElement[] {
  const j = ev.judgement;
  return [
    ...metricRow(t("status"), j.label, `status ${j.label.toLowerCase()}`),
    ...metricRow(t("expected"), ev.image.expected ?? t("na")),
    ...metricRow(t("maxScore"), fmt(j.maxScore)),
    ...metricRow(t("defectArea"), `${j.defectArea} px`),
    ...metricRow(t("regions"), String(j.bboxes.length)),
    ...metricRow(t("iou"), fmt(ev.iou)),
    ...metricRow(t("inference"), fmt(ev.image.inference_ms, 1, " ms")),
    ...metricRow(t("fitTime"), fmt(s.result.fit.fit_ms, 1, " ms")),
  ];
}

/** The numbers over all test images. */
export function summaryMetrics(t: Tr, lang: Lang, s: Session, methodName: (id: string) => string): HTMLElement[] {
  const sum = s.summary();
  const accuracy = sum.accuracy === null ? t("na") : `${pct(sum.accuracy)} (${sum.correct}/${sum.labelled})`;
  return [
    ...metricRow(t("accuracy"), withCi(t, accuracy, sum.accuracyCi)),
    ...metricRow(t("recall"), withCi(t, pct(sum.recall), sum.recallCi), "good"),
    ...metricRow(t("fpr"), withCi(t, pct(sum.fpr), sum.fprCi), "bad"),
    ...metricRow(t("meanIou"), fmt(sum.meanIou)),
    ...metricRow(t("pixelAuroc"), fmt(s.result.pixel_auroc ?? null)),
    ...refineRow(t, lang, s, methodName),
  ];
}

/** Which pixel-level method a CNN method narrows its regions with (methods/refine.py). */
function refineRow(t: Tr, lang: Lang, s: Session, methodName: (id: string) => string): HTMLElement[] {
  const refine = s.result.fit.refine;
  if (!refine) return [];
  const scores = Object.entries(refine.scores)
    .map(([id, v]) => `${id === "none" ? t("refineAsFound") : methodName(id)} ${v.toFixed(2)}`)
    .join(lang === "ja" ? "、" : ", ");
  return [
    h("dt", { title: t("refineHint", { scores }) }, t("refine")),
    h("dd", {}, refine.method ? methodName(refine.method) : t("refineNone")),
  ];
}

/** A captioned canvas. New ones each time: a late picture only reaches the one it was meant for. */
function picture(caption: string, draw: (canvas: HTMLCanvasElement) => Promise<void>): HTMLElement {
  const canvas = h("canvas", { width: VIEW_SIZE, height: VIEW_SIZE, class: "view-canvas" });
  void draw(canvas);
  return h("figure", { class: "view" }, canvas, h("figcaption", {}, caption));
}

/** Which normal images the test image `ev` was judged against: one place of one image, or all of them. */
export function comparedView(t: Tr, s: Session, ev: ImageEvaluation): HTMLElement[] {
  const { compares, normal_png: pngs, mean_png: mean, aspect = 1 } = s.result;
  const { train_names: used, excluded } = s.result.fit;
  if (!compares) return [];
  const near = ev.image.nearest;
  const png = near ? pngs?.[near.image] : undefined;
  const counts = { n: used?.length ?? 0, excluded: excluded.length ? t("comparedExcluded", { n: excluded.length }) : "" };
  const title = h("h3", {}, t("comparedTitle"));
  if (compares === "position" && mean) {
    const average = picture(t("comparedMean", counts), async (c) => drawInput(c, await decodePng(mean), aspect));
    return [title, h("div", { class: "views" }, average, h("p", { class: "hint wide" }, t("comparedPosition", counts)))];
  }
  if (compares !== "nearest" || !near || !png) {
    const text = compares === "nearest" ? "comparedNone" : compares === "color" ? "comparedColor" : "comparedPosition";
    return [title, h("p", { class: "hint" }, t(text, counts))];
  }
  const test = picture(t("comparedAt"), async (c) => drawPlace(c, await decodePng(ev.image.input_png), near.at, aspect));
  const normal = picture(near.image, async (c) => drawPlace(c, await decodePng(png), near.box, aspect));
  return [title, h("div", { class: "views" }, test, normal, h("p", { class: "hint" }, t("comparedNearest", counts)))];
}
