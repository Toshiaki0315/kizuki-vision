/** The preprocessing choice of the GUI, remembered per dataset between sessions. */
import { PREPROCESSING, type Preprocess } from "./engine";
import type { MessageKey } from "./i18n";

// Per dataset: alignment suits a single object (screws) but would wreck a board image.
const key = (dataset: string) => `kizuki.preprocess:${dataset}`;

export function readPreprocess(storage: { getItem(k: string): string | null }, dataset: string): Preprocess {
  const v = storage.getItem(key(dataset));
  return (PREPROCESSING as readonly string[]).includes(v ?? "") ? (v as Preprocess) : "none";
}

export function writePreprocess(storage: { setItem(k: string, v: string): void }, dataset: string, p: Preprocess): void {
  storage.setItem(key(dataset), p);
}

/** i18n key of a choice's label. */
export function preprocessLabelKey(p: Preprocess): MessageKey {
  return p === "none" ? "preprocessNone" : "preprocessAlign";
}
