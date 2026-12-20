/** Rows of the left list: the test images, the training-image check and the label check. */
import type { LabelVotes, TrainingVotes } from "../lib/consensus";
import type { TrainingRow } from "../lib/inspection";
import { isCorrect, outcome, OUTCOME_KEYS } from "../lib/outcome";
import type { ImageEvaluation } from "../lib/session";
import { fmt, h } from "./dom";
import { breakAfterUnderscores, type Tr } from "./parts";

/** "Methods: a, b, c (3/5)", or "none (0/5)". */
export function methodList(t: Tr, ids: string[], of: number, name: (id: string) => string): string {
  return ids.length === 0 ? `${t("none")} (0/${of})` : `${ids.map(name).join(t("listSeparator"))} (${ids.length}/${of})`;
}

/** A clickable list row: the image name, then two columns. */
function item(cls: string, title: string | undefined, onSelect: () => void, image: string, ...cells: HTMLElement[]): HTMLElement {
  return h(
    "button",
    { class: `image-item${cls}`, title, onclick: onSelect },
    h("span", { class: "name", title: image }, ...breakAfterUnderscores(image)),
    ...cells,
  );
}

const classes = (selected: boolean, excluded = false) => `${selected ? " selected" : ""}${excluded ? " excluded" : ""}`;

/** A test image with its verdict and whether that matches its label. */
export function testItem(t: Tr, e: ImageEvaluation, selected: boolean, onSelect: () => void): HTMLElement {
  const o = outcome(e.image.expected, e.judgement.label);
  const good = o !== null && isCorrect(o);
  return item(
    classes(selected),
    undefined,
    onSelect,
    e.image.image,
    h("span", { class: `chip ${e.judgement.label.toLowerCase()}`, title: `${t("verdictHeader")}: ${e.judgement.label}` }, e.judgement.label),
    o === null
      ? h("span", { class: "outcome muted" }, t("noLabel"))
      : h(
          "span",
          { class: `outcome ${good ? "ok" : "ng"}`, title: `${t(OUTCOME_KEYS[o])} (${t("expected")}: ${e.image.expected})` },
          good ? `✓ ${t("outcomeCorrect")}` : `✗ ${t(OUTCOME_KEYS[o])}`,
        ),
  );
}

/** A training image with its held-out score: an outlier, left out, or its verdict. */
export function trainingItem(t: Tr, r: TrainingRow, threshold: number, selected: boolean, onSelect: () => void): HTMLElement {
  const ng = r.score >= threshold;
  const chip = r.excluded
    ? h("span", { class: "chip off", title: t("trainExcludedHint") }, t("trainExcludedChip"))
    : r.outlier
      ? h("span", { class: "chip warn", title: t("trainOutlierHint") }, t("trainOutlier"))
      : h("span", { class: `chip ${ng ? "ng" : "ok"}` }, ng ? "NG" : "OK");
  return item(classes(selected, r.excluded), undefined, onSelect, r.image, h("span", { class: "score" }, fmt(r.score)), chip);
}

/** A training image with how many methods find it an outlier. */
export function votesItem(t: Tr, v: TrainingVotes, title: string, selected: boolean, onSelect: () => void): HTMLElement {
  const chip = v.excluded
    ? h("span", { class: "chip off", title: t("trainExcludedHint") }, t("trainExcludedChip"))
    : v.suspicious
      ? h("span", { class: "chip warn", title: t("consensusSuspiciousHint") }, t("trainOutlier"))
      : h("span", { class: "chip ok" }, "OK");
  return item(classes(selected, v.excluded), title, onSelect, v.image, h("span", { class: "score" }, `${v.flaggedBy.length}/${v.voters}`), chip);
}

/** A labelled test image with how many methods judge it against its label. */
export function labelItem(t: Tr, v: LabelVotes, title: string, selected: boolean, onSelect: () => void): HTMLElement {
  return item(
    classes(selected),
    title,
    onSelect,
    v.image,
    h("span", { class: `chip ${v.expected.toLowerCase()}`, title: `${t("expected")}: ${v.expected}` }, v.expected),
    v.suspicious
      ? h("span", { class: "chip warn", title: t("labelSuspiciousHint") }, `${t("trainOutlier")} ${v.against.length}/${v.voters}`)
      : h("span", { class: "outcome muted" }, `${v.against.length}/${v.voters}`),
  );
}

/**
 * Asks to compare all methods (or shows its progress) when a check needs them:
 * before any result with `analysed` < 2, else as a note above a partial tally.
 */
export function needCompare(t: Tr, analysed: number, total: number, progress: string | null, onCompare: () => void): HTMLElement {
  return h(
    "li",
    { class: `need-compare${analysed >= 2 ? " partial" : ""}` },
    h("span", { class: "muted" }, analysed >= 2 ? t("consensusPartial", { n: analysed, total }) : t("consensusNeedCompare")),
    progress
      ? h("span", { class: "progress" }, progress)
      : h(
          "button",
          { class: analysed >= 2 ? "link" : "action", onclick: onCompare },
          t(analysed >= 2 ? "consensusRunRest" : "consensusRunCompare"),
        ),
  );
}

/** A swatch and its meaning, under the score chart. */
export function legendItem(cls: string, text: string): HTMLElement {
  return h("span", { class: "item" }, h("span", { class: `swatch ${cls}` }), text);
}
