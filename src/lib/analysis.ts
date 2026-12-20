/**
 * Thresholding logic, ported from methods/base.py so the GUI's sliders react
 * instantly without asking the Python engine again.
 * Parity is pinned by src/lib/__fixtures__/parity.json (tools/gen_ts_parity.py).
 */

import { allowedNgCount } from "./fpr";

export interface ScoreMap {
  width: number;
  height: number;
  /** Row-major anomaly scores in [0, 1]. */
  data: ArrayLike<number>;
}

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
  area: number;
  maxScore: number;
}

export type Connectivity = 4 | 8;

const round6 = (v: number) => Math.round(v * 1e6) / 1e6;

interface Regions {
  labels: Int32Array;
  areas: number[]; // index = label, 0 = background
}

/** Label connected regions of `mask` (non-zero pixels). */
function labelRegions(mask: ArrayLike<number | boolean>, width: number, height: number, conn: Connectivity): Regions {
  const labels = new Int32Array(width * height);
  const areas = [0];
  const stack: number[] = [];
  const offsets =
    conn === 8
      ? [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]
      : [[0, -1], [-1, 0], [1, 0], [0, 1]];
  for (let start = 0; start < labels.length; start++) {
    if (!mask[start] || labels[start] !== 0) continue;
    const label = areas.length;
    let area = 0;
    labels[start] = label;
    stack.push(start);
    while (stack.length > 0) {
      const p = stack.pop()!;
      area++;
      const x = p % width;
      const y = (p - x) / width;
      for (const [dx, dy] of offsets) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const q = ny * width + nx;
        if (mask[q] && labels[q] === 0) {
          labels[q] = label;
          stack.push(q);
        }
      }
    }
    areas.push(area);
  }
  return { labels, areas };
}

function thresholdMask(map: ScoreMap, threshold: number): Uint8Array {
  const out = new Uint8Array(map.width * map.height);
  for (let i = 0; i < out.length; i++) out[i] = map.data[i] >= threshold ? 1 : 0;
  return out;
}

function anyRegion(map: ScoreMap, threshold: number, minArea: number, conn: Connectivity): boolean {
  const { areas } = labelRegions(thresholdMask(map, threshold), map.width, map.height, conn);
  return areas.some((a, i) => i > 0 && a >= minArea);
}

/** One box per connected region of >= minArea pixels scoring >= threshold, largest first. */
export function extractBBoxes(map: ScoreMap, threshold: number, minArea: number, conn: Connectivity = 8): BBox[] {
  const { width, height, data } = map;
  const { labels, areas } = labelRegions(thresholdMask(map, threshold), width, height, conn);
  const boxes = new Map<number, { x0: number; y0: number; x1: number; y1: number; max: number }>();
  for (let i = 0; i < labels.length; i++) {
    const l = labels[i];
    if (l === 0 || areas[l] < minArea) continue;
    const x = i % width;
    const y = (i - x) / width;
    const b = boxes.get(l);
    if (!b) boxes.set(l, { x0: x, y0: y, x1: x, y1: y, max: data[i] });
    else {
      b.x0 = Math.min(b.x0, x);
      b.x1 = Math.max(b.x1, x);
      b.y1 = Math.max(b.y1, y);
      b.max = Math.max(b.max, data[i]);
    }
  }
  return [...boxes.entries()]
    .map(([l, b]) => ({
      x: b.x0,
      y: b.y0,
      w: b.x1 - b.x0 + 1,
      h: b.y1 - b.y0 + 1,
      area: areas[l],
      maxScore: round6(b.max),
    }))
    .sort((a, b) => b.area - a.area || a.y - b.y || a.x - b.x);
}

/**
 * Highest threshold at which a region of >= minArea pixels survives (0 if none can).
 *
 * Same answer as trying every map value as a threshold, in one pass: pixels are
 * switched on from the highest score down and merged with lit neighbours
 * (union-find); the score of the pixel that first grows a region to `minArea`
 * is the answer, because every higher threshold lit only smaller regions.
 */
export function regionScore(map: ScoreMap, minArea: number, conn: Connectivity = 8): number {
  const { width, height, data } = map;
  const n = width * height;
  if (n === 0) return 0;
  // Bucket the pixels by score (counting sort into BUCKETS bins, highest first) and
  // sort a bucket only when the scan reaches it: usually a few top buckets suffice.
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = data[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!(hi >= lo)) return 0; // only NaN
  const scale = hi > lo ? BUCKETS / (hi - lo) : 0;
  const bucketOf = (v: number) => BUCKETS - 1 - Math.min(BUCKETS - 1, Math.floor((v - lo) * scale));
  const start = new Int32Array(BUCKETS + 1);
  for (let i = 0; i < n; i++) if (!Number.isNaN(data[i])) start[bucketOf(data[i]) + 1]++;
  for (let b = 0; b < BUCKETS; b++) start[b + 1] += start[b];
  const order = new Uint32Array(start[BUCKETS]);
  const fill = start.slice(0, BUCKETS);
  for (let i = 0; i < n; i++) if (!Number.isNaN(data[i])) order[fill[bucketOf(data[i])]++] = i;

  const parent = new Int32Array(n).fill(-1); // -1 = off
  const size = new Int32Array(n);
  const find = (p: number) => {
    let r = p;
    while (parent[r] !== r) r = parent[r];
    while (parent[p] !== r) {
      const next = parent[p];
      parent[p] = r;
      p = next;
    }
    return r;
  };
  const offsets = conn === 8 ? NEIGHBOURS_8 : NEIGHBOURS_4;
  const need = Math.max(1, minArea);
  for (let b = 0; b < BUCKETS; b++) {
    if (start[b] === start[b + 1]) continue;
    const bucket = order.subarray(start[b], start[b + 1]).sort((x, y) => data[y] - data[x]);
    for (let k = 0; k < bucket.length; k++) {
      const p = bucket[k];
      parent[p] = p;
      size[p] = 1;
      let root = p;
      const x = p % width;
      const y = (p - x) / width;
      for (let o = 0; o < offsets.length; o += 2) {
        const nx = x + offsets[o];
        const ny = y + offsets[o + 1];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const q = ny * width + nx;
        if (parent[q] === -1) continue;
        const other = find(q);
        if (other === root) continue;
        const big = size[root] >= size[other] ? root : other; // union by size
        const small = big === root ? other : root;
        parent[small] = big;
        size[big] += size[small];
        root = big;
      }
      if (size[root] >= need) return data[p];
    }
  }
  return 0;
}

const BUCKETS = 1024;
const NEIGHBOURS_8 = [-1, -1, 0, -1, 1, -1, -1, 0, 1, 0, -1, 1, 0, 1, 1, 1];
const NEIGHBOURS_4 = [0, -1, -1, 0, 1, 0, 0, 1];

/**
 * Smallest threshold at which the normal maps are OK, clipped to [0.05, 0.99].
 * With `allowedFpr` > 0, up to floor(allowedFpr * n) of the n maps may be NG
 * (same as `compute_auto_threshold` in methods/base.py).
 */
export function autoThreshold(normalMaps: ScoreMap[], minArea: number, allowedFpr = 0): number {
  if (!(allowedFpr >= 0 && allowedFpr < 1)) throw new RangeError(`allowedFpr must be in [0, 1): ${allowedFpr}`);
  if (normalMaps.length === 0) return 0.5;
  const allowedNg = allowedNgCount(allowedFpr, normalMaps.length);
  // The threshold sits on the (allowedNg + 1)-th highest region score. A map's region
  // score never exceeds its highest pixel: search the maps with the highest peaks
  // first and stop once no remaining peak can enter the top allowedNg + 1.
  const peaks = normalMaps.map((m) => {
    let top = 0;
    for (let i = 0; i < m.data.length; i++) if (m.data[i] > top) top = m.data[i];
    return { m, top };
  });
  peaks.sort((a, b) => b.top - a.top);
  const keep = allowedNg + 1;
  const best: number[] = []; // highest region scores so far, descending, at most `keep`
  for (const { m, top } of peaks) {
    if (best.length === keep && top <= best[keep - 1]) break;
    const score = regionScore(m, minArea);
    let i = best.length;
    while (i > 0 && best[i - 1] < score) i--;
    best.splice(i, 0, score);
    if (best.length > keep) best.pop();
  }
  const decisive = best.length === keep ? best[keep - 1] : 0;
  return round6(Math.min(0.99, Math.max(0.05, decisive + 1e-6)));
}

export interface Judgement {
  label: "OK" | "NG";
  bboxes: BBox[];
  defectArea: number;
  maxScore: number;
  /** 1 where a pixel belongs to a reported defect region. */
  mask: Uint8Array;
}

export function judge(map: ScoreMap, threshold: number, minArea: number): Judgement {
  const bboxes = extractBBoxes(map, threshold, minArea);
  const raw = thresholdMask(map, threshold);
  const { labels, areas } = labelRegions(raw, map.width, map.height, 8);
  const mask = new Uint8Array(raw.length);
  for (let i = 0; i < mask.length; i++) mask[i] = labels[i] > 0 && areas[labels[i]] >= minArea ? 1 : 0;
  let maxScore = 0;
  for (let i = 0; i < map.data.length; i++) maxScore = Math.max(maxScore, map.data[i]);
  return {
    label: bboxes.length > 0 ? "NG" : "OK",
    bboxes,
    defectArea: bboxes.reduce((s, b) => s + b.area, 0),
    maxScore: round6(maxScore),
    mask,
  };
}

/** Intersection over union of two binary masks; 1 when both are empty. */
export function iou(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error(`mask sizes differ: ${a.length} vs ${b.length}`);
  let inter = 0;
  let union = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] > 0;
    const y = b[i] > 0;
    if (x && y) inter++;
    if (x || y) union++;
  }
  return union === 0 ? 1 : inter / union;
}
