/** Small view parts shared by the screens of the main window. */
import type { MessageKey } from "../lib/i18n";
import { ciRange, h } from "./dom";

/** A message in the current language. */
export type Tr = (key: MessageKey, vars?: Record<string, string | number>) => string;

/** The title bar with the language switch. */
export function appHeader(t: Tr, onToggleLang: () => void): HTMLElement {
  return h(
    "header",
    { class: "app-header" },
    // The app's name is in the window's title bar; here only what the app is for.
    h("h1", {}, h("span", { class: "subtitle" }, t("appSubtitle"))),
    h("button", { class: "lang", onclick: onToggleLang }, t("language")),
  );
}

export interface SelectOption {
  value: string | number;
  label: string;
  selected: boolean;
}

/** A labelled drop-down list, with `hint` as its tooltip. */
export function selectField(
  label: string,
  hint: string,
  options: SelectOption[],
  onChange: (value: string) => void,
  { cls = "field", disabled = false }: { cls?: string; disabled?: boolean } = {},
): HTMLElement {
  const select = h(
    "select",
    { "aria-label": label, disabled },
    ...options.map((o) => h("option", { value: o.value, selected: o.selected }, o.label)),
  );
  select.addEventListener("change", () => onChange(select.value));
  return h("label", { class: cls, title: hint }, h("span", {}, label), select);
}

/** A label and its value in a `<dl class="metrics">`. */
export function metricRow(label: string, value: Node | string, cls = ""): HTMLElement[] {
  return [h("dt", {}, label), h("dd", { class: cls }, value)];
}

/** A rate with its 95% interval underneath, small. */
export function withCi(t: Tr, value: string, ci: readonly [number, number] | null): Node {
  if (ci === null) return document.createTextNode(value);
  return h("span", {}, value, h("span", { class: "ci", title: t("ciHint") }, `${t("ciLabel")} ${ciRange(ci)}`));
}

/** A file name with line-break opportunities after each "_" (ng_missing_pad_00.png wraps at a word). */
export function breakAfterUnderscores(name: string): (string | HTMLElement)[] {
  return name.split(/(?<=_)/).flatMap((part, i) => (i === 0 ? [part] : [h("wbr", {}), part]));
}
