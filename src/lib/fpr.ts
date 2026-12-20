/** Allowed false-positive rate of the auto threshold, remembered between sessions. */

export const ALLOWED_FPRS = [0, 0.01, 0.02, 0.05, 0.1] as const;
const KEY = "kizuki.allowedFpr";

export function readAllowedFpr(storage: { getItem(k: string): string | null }): number {
  const v = Number(storage.getItem(KEY));
  return (ALLOWED_FPRS as readonly number[]).includes(v) ? v : 0;
}

export function writeAllowedFpr(storage: { setItem(k: string, v: string): void }, rate: number): void {
  storage.setItem(KEY, String(rate));
}
