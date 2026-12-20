/** The method guide: every method as a card, grouped by family, with the one in use marked. */
import type { MethodInfo } from "../lib/engine";
import { localize, type Lang, type MessageKey } from "../lib/i18n";
import { h } from "./dom";
import type { Tr } from "./parts";

/** The families, in reading order (simple statistics first, pretrained CNNs last), and their methods. */
const FAMILIES: [MessageKey, string[]][] = [
  ["familyColor", ["color_hist_diff", "mahalanobis_global", "gmm_color", "pixel_zscore", "isolation_forest_patch"]],
  ["familyStructure", ["edge_diff", "local_variance", "fft_residual", "ssim_diff"]],
  ["familyPatch", ["padim_lite", "patchcore_lite", "pca_patch"]],
  ["familyCnn", ["padim_cnn", "patchcore_cnn"]],
];

/** The methods by family; one the list above does not know goes last, under "other". */
export function groupMethods(methods: MethodInfo[]): { family: MessageKey; methods: MethodInfo[] }[] {
  const known = new Set(FAMILIES.flatMap(([, ids]) => ids));
  const groups = FAMILIES.map(([family, ids]) => ({ family, methods: methods.filter((m) => ids.includes(m.id)) }));
  groups.push({ family: "familyOther", methods: methods.filter((m) => !known.has(m.id)) });
  return groups.filter((g) => g.methods.length > 0);
}

function card(t: Tr, lang: Lang, m: MethodInfo, inUse: boolean): HTMLElement {
  const list = (items: string[]) => h("ul", {}, ...items.map((s) => h("li", {}, s)));
  const part = (label: MessageKey, cls: string, body: Node) => [h("h4", { class: cls }, `【${t(label)}】`), body];
  const tag = m.tag ? localize(m.tag, lang) : "";
  return h(
    "article",
    { class: `guide-card${inUse ? " selected" : ""}` },
    inUse ? h("span", { class: "in-use" }, `▶ ${t("guideInUse")}`) : "",
    h("h3", { class: "method-name" }, localize(m.name, lang)),
    tag ? h("span", { class: "method-tag" }, tag) : "",
    ...part("summary", "", h("p", {}, localize(m.summary, lang))),
    ...part("algorithm", "", h("p", {}, localize(m.algorithm, lang))),
    ...part("pros", "pros", list(localize(m.pros, lang) ?? [])),
    ...part("cons", "cons", list(localize(m.cons, lang) ?? [])),
  );
}

export function guideView(t: Tr, lang: Lang, methods: MethodInfo[], methodId: string): HTMLElement[] {
  const current = methods.find((m) => m.id === methodId);
  const groups = groupMethods(methods).map((g) =>
    h(
      "section",
      { class: "guide-group" },
      h("h3", {}, t(g.family)),
      h("div", { class: "guide-cards" }, ...g.methods.map((m) => card(t, lang, m, m.id === methodId))),
    ),
  );
  if (!current) return groups;
  const jump = () => groups.map((g) => g.querySelector(".guide-card.selected")).find((c) => c)?.scrollIntoView({ behavior: "smooth", block: "center" });
  const bar = h(
    "div",
    { class: "guide-current" },
    h("span", {}, `${t("guideInUse")}: `, h("strong", {}, localize(current.name, lang))),
    h("button", { class: "small", onclick: jump }, t("guideJump")),
  );
  return [bar, ...groups];
}
