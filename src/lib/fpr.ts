/** Allowed false-positive rate of the auto threshold, remembered between sessions. */

export const ALLOWED_FPRS = [0, 0.01, 0.02, 0.05, 0.1] as const;
/**
 * 2%: on `ネジ検査` (100 normal images) the rate measured on the test images
 * stays close (1.9-3.1% on average over all methods) while more defects are
 * found than at 0%. With ~10 normal images it still allows none.
 */
export const DEFAULT_ALLOWED_FPR = 0.02;
const KEY = "kizuki.allowedFpr";

export function readAllowedFpr(storage: { getItem(k: string): string | null }): number {
  const raw = storage.getItem(KEY);
  const v = raw === null || raw.trim() === "" ? NaN : Number(raw);
  return (ALLOWED_FPRS as readonly number[]).includes(v) ? v : DEFAULT_ALLOWED_FPR;
}

export function writeAllowedFpr(storage: { setItem(k: string, v: string): void }, rate: number): void {
  storage.setItem(KEY, String(rate));
}

/** How many of `n` held-out normal images may be NG at this rate (as in `autoThreshold`). */
export function allowedNgCount(rate: number, n: number): number {
  return Math.floor(rate * n + 1e-9);
}
