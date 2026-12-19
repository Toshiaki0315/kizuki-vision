import en from "../i18n/en.json";
import ja from "../i18n/ja.json";

export type Lang = "ja" | "en";
export type MessageKey = keyof typeof ja;

const MESSAGES: Record<Lang, Record<string, string>> = { ja, en };

/** Message for `key`, with `{name}` placeholders filled from `vars`. */
export function t(lang: Lang, key: MessageKey, vars: Record<string, string | number> = {}): string {
  const msg = MESSAGES[lang][key] ?? key;
  return msg.replace(/\{(\w+)\}/g, (m, name: string) => (name in vars ? String(vars[name]) : m));
}

/** Pick the `lang` entry of bilingual method metadata, falling back to the other language. */
export function localize<T>(value: Partial<Record<Lang, T>>, lang: Lang): T {
  return (value[lang] ?? value[lang === "ja" ? "en" : "ja"]) as T;
}
