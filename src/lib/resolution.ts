/** Analysis resolution: the long side of the analysis image in pixels (aspect ratio kept). */

export const RESOLUTIONS = [64, 96, 128, 160] as const;
export const DEFAULT_RESOLUTION = 64;
const KEY = "kizuki.resolution";
const BASE_MAX_MIN_AREA = 200;

/** Same physical area in pixels after changing the resolution (area grows with the square). */
export function scaleMinArea(area: number, from: number, to: number): number {
  return Math.max(1, Math.round(area * (to / from) ** 2));
}

/** Upper end of the min-area slider for a resolution (200 px at 64). */
export function maxMinArea(size: number): number {
  return Math.round(BASE_MAX_MIN_AREA * (size / DEFAULT_RESOLUTION) ** 2);
}

export function readResolution(storage: { getItem(k: string): string | null }): number {
  const v = Number(storage.getItem(KEY));
  return (RESOLUTIONS as readonly number[]).includes(v) ? v : DEFAULT_RESOLUTION;
}

export function writeResolution(storage: { setItem(k: string, v: string): void }, size: number): void {
  storage.setItem(KEY, String(size));
}
