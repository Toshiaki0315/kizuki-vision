/** The method comparison panel: its controls, the recommendation, the settings search outcome and the table. */
import { indistinguishableFromBest, type CompareRow, type SortDir, type SortKey } from "../lib/compare";
import type { MessageKey } from "../lib/i18n";
import { preprocessLabelKey } from "../lib/preprocess";
import { recommend } from "../lib/recommend";
import { bestPerSetting, recommendSetting, sameSetting, type Setting, type SettingPick, type SettingRows } from "../lib/search";
import { ciRange, fmt, h, pct } from "./dom";
import type { Tr } from "./parts";

export interface CompareSort {
  key: SortKey;
  dir: SortDir;
}

/** "128 px · Align" */
export function settingLabel(t: Tr, st: Setting): string {
  return `${st.size} px${t("partSeparator")}${t(preprocessLabelKey(st.preprocess))}`;
}

/** Sorting by `key`: the other way round when it is the current key, else best first. */
export function nextSort(current: CompareSort, key: SortKey): CompareSort {
  if (current.key === key) return { key, dir: current.dir === "asc" ? "desc" : "asc" };
  const lowerIsBetter = key === "fpr" || key === "fitMs" || key === "inferMs";
  return { key, dir: lowerIsBetter ? "asc" : "desc" };
}

export interface ControlsArgs {
  /** Progress of the comparison of every method, while it runs. */
  compareProgress: string | null;
  /** Methods with no result yet. */
  missing: number;
  analysed: number;
  /** Progress of the settings search, while it runs. */
  searchProgress: string | null;
  /** Methods that failed in the last comparison. */
  errors: string[];
  onCompare: () => void;
  onSearch: () => void;
  onCancelSearch: () => void;
}

/** The buttons (or the progress) of the comparison and the settings search. */
export function compareControls(t: Tr, a: ControlsArgs): HTMLElement {
  const controls = h("div", { class: "compare-controls" });
  if (a.compareProgress) controls.append(h("span", { class: "progress" }, a.compareProgress));
  else if (a.missing > 0)
    controls.append(
      h(
        "button",
        { class: "action", onclick: a.onCompare },
        a.analysed === 0 ? t("compareRun") : t("compareRunMissing", { n: a.missing }),
      ),
    );
  if (a.searchProgress)
    controls.append(
      h("span", { class: "progress" }, a.searchProgress),
      h("button", { class: "small", onclick: a.onCancelSearch }, t("searchCancel")),
    );
  else if (!a.compareProgress)
    controls.append(h("button", { class: "small", title: t("searchHint"), onclick: a.onSearch }, t("searchRun")));
  if (a.errors.length > 0) controls.append(h("span", { class: "error-text" }, t("compareErrors", { methods: a.errors.join(", ") })));
  return controls;
}

/** What a recommendation rests on: the accuracy with its interval, and the time per image. */
function keyFigures(t: Tr, row: CompareRow): string {
  return `${t("colAccuracy")} ${pct(row.accuracy)} (${t("ciLabel")} ${ciRange(row.ci.accuracy)})${t("listSeparator")}${t("inferShort")} ${fmt(row.inferMs, 1, " ms")}`;
}

/** The method to use (accurate first, then fast), with a button to switch to it. */
export function recommendation(
  t: Tr,
  rows: CompareRow[],
  missing: number,
  methodId: string,
  name: (id: string) => string,
  onUse: (method: string) => void,
): HTMLElement[] {
  const rec = recommend(rows);
  if (!rec) return [];
  const row = rows.find((r) => r.method === rec.method)!;
  const list = rec.contenders.filter((m) => m !== rec.method).map(name).join(t("listSeparator"));
  const why = {
    clear: () => t("recommendClear"),
    fastest: () => t("recommendTiedFastest", { others: list }),
    accurate: () => t("recommendTiedAccurate", { others: list }),
    faster: () => t("recommendFaster", { best: name(rec.mostAccurate), others: list, times: rec.speedup.toFixed(1) }),
  }[rec.reason]();
  return [
    h(
      "div",
      { class: "recommend" },
      h(
        "p",
        {},
        h("strong", {}, `${t("recommendLabel")}: ${name(rec.method)}`),
        ` — ${keyFigures(t, row)}`,
      ),
      h("p", { class: "hint" }, why, missing > 0 ? ` ${t("recommendPartial", { n: missing })}` : ""),
      rec.method === methodId
        ? h("span", { class: "muted" }, t("recommendInUse"))
        : h("button", { class: "small", onclick: () => onUse(rec.method) }, t("recommendUse")),
    ),
  ];
}

export interface SearchOutcome {
  results: SettingRows[];
  /** "setting · method" of the analyses that failed. */
  errors: string[];
  /** The min area or the allowed false-positive rate changed since. */
  stale: boolean;
}

/** The settings search's outcome: the setting to use, and the best method of each setting. */
export function searchResult(
  t: Tr,
  s: SearchOutcome,
  /** The setting and method in use. */
  current: { setting: Setting; method: string },
  name: (id: string) => string,
  onApply: (pick: SettingPick) => void,
): HTMLElement[] {
  const rec = recommendSetting(s.results);
  const inUse = (p: SettingPick) => sameSetting(p.setting, current.setting) && p.row.method === current.method;
  const label = (p: SettingPick) => `${settingLabel(t, p.setting)}${t("partSeparator")}${name(p.row.method)}`;
  const others = rec ? rec.contenders.length - 1 : 0;
  const why = !rec
    ? ""
    : {
        clear: () => t("searchClear"),
        fastest: () => t("searchTiedFastest", { n: others }),
        accurate: () => t("searchTiedAccurate", { n: others }),
        faster: () => t("searchFaster", { best: label(rec.mostAccurate), n: others, times: rec.speedup.toFixed(1) }),
      }[rec.reason]();
  const tied = rec?.contenders ?? [];
  const table = h(
    "table",
    { class: "compare-table search-table" },
    h(
      "thead",
      {},
      h("tr", {}, ...(["searchColSetting", "searchColMethod", "colAccuracy", "inferShort"] as MessageKey[]).map((k) => h("th", {}, t(k)))),
    ),
    h(
      "tbody",
      {},
      ...bestPerSetting(s.results).map((p) => {
        const inContention = tied.some((c) => sameSetting(c.setting, p.setting) && c.row.method === p.row.method);
        return h(
          "tr",
          {
            class: [inUse(p) ? "selected" : "", inContention ? "tie-best" : ""].join(" ").trim(),
            title: t("searchRowHint"),
            onclick: () => onApply(p),
          },
          h("td", {}, settingLabel(t, p.setting)),
          h("td", {}, name(p.row.method)),
          h("td", { class: "num" }, pct(p.row.accuracy), h("span", { class: "ci" }, ciRange(p.row.ci.accuracy))),
          h("td", { class: "num" }, fmt(p.row.inferMs, 1, " ms")),
        );
      }),
    ),
  );
  return [
    h(
      "div",
      { class: "recommend search-result" },
      h("h3", {}, t("searchTitle")),
      rec
        ? h(
            "p",
            {},
            h("strong", {}, `${t("recommendLabel")}: ${label(rec.pick)}`),
            ` — ${keyFigures(t, rec.pick.row)}`,
          )
        : h("p", { class: "muted" }, t("searchNoLabels")),
      why ? h("p", { class: "hint" }, why) : null,
      s.stale ? h("p", { class: "search-stale" }, t("searchStale")) : null,
      s.errors.length ? h("p", { class: "error-text" }, t("searchErrors", { list: s.errors.join(t("listSeparator")) })) : null,
      rec
        ? inUse(rec.pick)
          ? h("span", { class: "muted" }, t("searchInUse"))
          : h("button", { class: "small", onclick: () => onApply(rec.pick) }, t("searchApply"))
        : null,
      h("div", { class: "table-wrap" }, table),
    ),
  ];
}

const COLUMNS: [SortKey, MessageKey, (r: CompareRow) => string][] = [
  ["imageAuroc", "colAuroc", (r) => fmt(r.imageAuroc)],
  ["pixelAuroc", "colPixelAuroc", (r) => fmt(r.pixelAuroc)],
  ["accuracy", "colAccuracy", (r) => pct(r.accuracy)],
  ["recall", "colRecall", (r) => pct(r.recall)],
  ["fpr", "colFpr", (r) => pct(r.fpr)],
  ["meanIou", "colIou", (r) => fmt(r.meanIou)],
  ["autoThreshold", "autoThrShort", (r) => fmt(r.autoThreshold)],
  ["fitMs", "fitShort", (r) => fmt(r.fitMs, 0, " ms")],
  ["inferMs", "inferShort", (r) => fmt(r.inferMs, 1, " ms")],
];

/** The table of every method: the analysed ones (sorted rows), then `pending`, the ones with no figures yet. */
export function compareTable(
  t: Tr,
  rows: CompareRow[],
  sort: CompareSort,
  methodId: string,
  name: (id: string) => string,
  onSort: (key: SortKey) => void,
  onSelect: (method: string) => void,
  pending: string[] = [],
): HTMLElement[] {
  const arrow = (key: SortKey) => (sort.key === key ? (sort.dir === "asc" ? " ▲" : " ▼") : "");
  const ties = indistinguishableFromBest(rows, sort.key);
  const table = h(
    "table",
    { class: "compare-table" },
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        h("th", {}, t("method")),
        ...COLUMNS.map(([key, label]) => h("th", { class: "sortable", onclick: () => onSort(key) }, t(label) + arrow(key))),
      ),
    ),
    h(
      "tbody",
      {},
      ...rows.map((r) =>
        h(
          "tr",
          {
            class: [r.method === methodId ? "selected" : "", ties.has(r.method) ? "tie-best" : ""].join(" ").trim(),
            title: ties.has(r.method) ? t("compareTieHint") : "",
            onclick: () => onSelect(r.method),
          },
          h("td", {}, name(r.method)),
          ...COLUMNS.map(([key, , cell]) => {
            const ci = key === "accuracy" || key === "recall" || key === "fpr" ? r.ci[key] : null;
            return h("td", { class: "num" }, cell(r), ci ? h("span", { class: "ci" }, ciRange(ci)) : "");
          }),
        ),
      ),
      ...pending.map((m) =>
        h(
          "tr",
          { class: `pending${m === methodId ? " selected" : ""}`, onclick: () => onSelect(m) },
          h("td", {}, name(m)),
          h("td", { class: "muted", colspan: String(COLUMNS.length) }, t("compareNotAnalysed")),
        ),
      ),
    ),
  );
  // The top method is among `ties` itself: the others are what the test images cannot tell apart from it.
  const note =
    ties.size === 0
      ? h("p", { class: "hint tie-note" }, t("compareCiNote"))
      : h(
          "p",
          { class: "hint tie-note" },
          h("span", { class: "tie-swatch" }),
          ties.size > 1 ? t("compareTieNote", { n: ties.size - 1 }) : t("compareTieNone"),
        );
  return [h("div", { class: "table-wrap" }, table), note];
}
