/** Settings search: every resolution x preprocessing, every method, then the setting to use. */
import type { CompareRow } from "./compare";
import { PREPROCESSING, type Preprocess } from "./engine";
import { recommend, type RecommendReason } from "./recommend";
import { RESOLUTIONS } from "./resolution";

export interface Setting {
  size: number;
  preprocess: Preprocess;
}

export interface SettingRows {
  setting: Setting;
  rows: CompareRow[];
}

/** A method under a setting. */
export interface SettingPick {
  setting: Setting;
  row: CompareRow;
}

export interface SettingRecommendation {
  pick: SettingPick;
  reason: RecommendReason;
  /** Combinations the test images cannot tell apart from the most accurate one, best first. */
  contenders: SettingPick[];
  mostAccurate: SettingPick;
  speedup: number;
}

/** Every resolution with every preprocessing, small and plain first. */
export function searchGrid(): Setting[] {
  return RESOLUTIONS.flatMap((size) => PREPROCESSING.map((preprocess) => ({ size, preprocess })));
}

export const sameSetting = (a: Setting, b: Setting) => a.size === b.size && a.preprocess === b.preprocess;

// Ids sort in grid order, so a full tie goes to the smaller, plainer setting.
const pickId = (index: number, method: string) => `${String(index).padStart(3, "0")}\u0001${method}`;

function byAccuracy(a: CompareRow, b: CompareRow): number {
  return b.accuracy! - a.accuracy! || (b.imageAuroc ?? -1) - (a.imageAuroc ?? -1) || a.inferMs - b.inferMs;
}

/** The most accurate method of each setting (settings without labelled results left out). */
export function bestPerSetting(results: SettingRows[]): SettingPick[] {
  return results.flatMap(({ setting, rows }) => {
    const rated = rows.filter((r) => r.accuracy !== null).sort(byAccuracy);
    return rated.length ? [{ setting, row: rated[0] }] : [];
  });
}

/**
 * The setting and method to use: `recommend` over the best method of each
 * setting (the rows `bestPerSetting` shows), so the pick is always one of them.
 */
export function recommendSetting(results: SettingRows[]): SettingRecommendation | null {
  const picks = new Map<string, SettingPick>();
  const rows = results.flatMap(({ setting, rows }, index) => {
    const best = bestPerSetting([{ setting, rows }])[0];
    if (!best) return [];
    const id = pickId(index, best.row.method);
    picks.set(id, best);
    return [{ ...best.row, method: id }];
  });
  const rec = recommend(rows);
  if (!rec) return null;
  return {
    pick: picks.get(rec.method)!,
    contenders: rec.contenders.map((id) => picks.get(id)!),
    mostAccurate: picks.get(rec.mostAccurate)!,
    speedup: rec.speedup,
    reason: rec.reason,
  };
}

/**
 * Run `fn` on every task, at most `concurrency` at a time, in order of start.
 * Stops starting new ones once `isCancelled()`; failures are collected, not thrown.
 */
export async function runPool<T, R>(
  tasks: T[],
  concurrency: number,
  fn: (task: T) => Promise<R>,
  onProgress: (done: number, total: number) => void = () => {},
  isCancelled: () => boolean = () => false,
): Promise<{ results: (R | undefined)[]; errors: { task: T; error: string }[]; cancelled: boolean }> {
  const results: (R | undefined)[] = new Array(tasks.length);
  const errors: { task: T; error: string }[] = [];
  let next = 0;
  let done = 0;
  let cancelled = false;
  const worker = async () => {
    while (next < tasks.length) {
      if (isCancelled()) {
        cancelled = true;
        return;
      }
      const i = next++;
      try {
        results[i] = await fn(tasks[i]);
      } catch (e) {
        errors.push({ task: tasks[i], error: e instanceof Error ? e.message : String(e) });
      }
      done++;
      onProgress(done, tasks.length);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, Math.min(concurrency, tasks.length)) }, worker));
  return { results, errors, cancelled };
}
