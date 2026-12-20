/** Training images the user left out of the fit, remembered per dataset between sessions. */

const key = (dataset: string) => `kizuki.exclude:${dataset}`;

const normalise = (names: string[]) => [...new Set(names)].sort();

export function readExclusions(storage: { getItem(k: string): string | null }, dataset: string): string[] {
  try {
    const v: unknown = JSON.parse(storage.getItem(key(dataset)) ?? "[]");
    return Array.isArray(v) ? normalise(v.filter((n): n is string => typeof n === "string")) : [];
  } catch {
    return [];
  }
}

export function writeExclusions(storage: { setItem(k: string, v: string): void }, dataset: string, names: string[]): void {
  storage.setItem(key(dataset), JSON.stringify(normalise(names)));
}

/** `names` with `name` added, or removed if it was there. */
export function toggled(names: string[], name: string): string[] {
  return names.includes(name) ? names.filter((n) => n !== name) : normalise([...names, name]);
}
