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

/** Up to this many normal maps, the auto threshold also covers `normalBound` (as in methods/base.py). */
export const SMALL_CALIBRATION = 20;
/** The least tail `normalBound` leaves above it. */
const MIN_TAIL = 0.01;

const poly = (c: number[], x: number) => c.reduce((acc, k) => acc * x + k, 0);
// Wichura (1988), Algorithm AS241, as in Python's statistics.NormalDist.inv_cdf.
const AS241_A = [2.5090809287301226727e3, 3.3430575583588128105e4, 6.7265770927008700853e4, 4.5921953931549871457e4, 1.3731693765509461125e4, 1.9715909503065514427e3, 1.3314166789178437745e2, 3.387132872796366608];
const AS241_B = [5.2264952788528545610e3, 2.8729085735721942674e4, 3.9307895800092710610e4, 2.1213794301586595867e4, 5.3941960214247511077e3, 6.8718700749205790830e2, 4.2313330701600911252e1, 1];
const AS241_C = [7.7454501427834140764e-4, 2.27238449892691845833e-2, 2.4178072517745061177e-1, 1.27045825245236838258, 3.64784832476320460504, 5.7694972214606914055, 4.6303378461565452959, 1.42343711074968357734];
const AS241_D = [1.05075007164441684324e-9, 5.475938084995344946e-4, 1.51986665636164571966e-2, 1.4810397642748007459e-1, 6.8976733498510000455e-1, 1.6763848301838038494, 2.05319162663775882187, 1];
const AS241_E = [2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.2426609473880784386e-3, 2.6532189526576123093e-2, 2.9656057182850489123e-1, 1.7848265399172913358, 5.4637849111641143699, 6.6579046435011037772];
const AS241_F = [2.04426310338993978564e-15, 1.4215117583164458887e-7, 1.8463183175100546818e-5, 7.868691311456132591e-4, 1.4875361290850615025e-2, 1.3692988092273580531e-1, 5.9983220655588793769e-1, 1];

/** Quantile of the standard normal distribution at `p` in (0, 1). */
export function normalQuantile(p: number): number {
  if (!(p > 0 && p < 1)) throw new RangeError(`p must be in (0, 1): ${p}`);
  const q = p - 0.5;
  if (Math.abs(q) <= 0.425) {
    const r = 0.180625 - q * q;
    return (poly(AS241_A, r) * q) / poly(AS241_B, r);
  }
  let r = Math.sqrt(-Math.log(q <= 0 ? p : 1 - p));
  let x: number;
  if (r <= 5) {
    r -= 1.6;
    x = poly(AS241_C, r) / poly(AS241_D, r);
  } else {
    r -= 5;
    x = poly(AS241_E, r) / poly(AS241_F, r);
  }
  return q < 0 ? -x : x;
}

/**
 * Score a new normal image exceeds with probability max(allowedFpr, 1%), from a
 * normal distribution fitted to 2..SMALL_CALIBRATION normal scores; null otherwise
 * (same as `normal_bound` in methods/base.py). Just above the highest of n scores,
 * a new normal image scores higher with probability about 1 / (n + 1).
 */
export function normalBound(scores: number[], allowedFpr: number): number | null {
  const n = scores.length;
  if (n < 2 || n > SMALL_CALIBRATION) return null;
  const mean = scores.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  return mean + normalQuantile(1 - Math.max(allowedFpr, MIN_TAIL)) * sd;
}

/** `autoThreshold` from the normal maps' region scores (all of them, in any order). */
export function thresholdFromScores(scores: number[], allowedFpr = 0): number {
  if (scores.length === 0) return 0.5;
  const kept = [...scores].sort((a, b) => b - a).slice(allowedNgCount(allowedFpr, scores.length));
  const bound = scores.length <= SMALL_CALIBRATION ? normalBound(kept, allowedFpr) : null;
  const threshold = Math.max(kept[0], bound ?? -Infinity);
  return round6(Math.min(0.99, Math.max(0.05, threshold + 1e-6)));
}

/**
 * Smallest threshold at which the normal maps are OK, clipped to [0.05, 0.99].
 * With `allowedFpr` > 0, up to floor(allowedFpr * n) of the n maps may be NG; with
 * few maps it is raised to `normalBound` of the scores that must be OK
 * (same as `compute_auto_threshold` in methods/base.py).
 */
export function autoThreshold(normalMaps: ScoreMap[], minArea: number, allowedFpr = 0): number {
  if (!(allowedFpr >= 0 && allowedFpr < 1)) throw new RangeError(`allowedFpr must be in [0, 1): ${allowedFpr}`);
  if (normalMaps.length === 0) return 0.5;
  const allowedNg = allowedNgCount(allowedFpr, normalMaps.length);
  if (normalMaps.length <= SMALL_CALIBRATION) {
    return thresholdFromScores(normalMaps.map((m) => regionScore(m, minArea)), allowedFpr);
  }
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

/**
 * OK / NG and the defect regions at `threshold` and `minArea`. With a `focus` (CNN
 * methods, methods/refine.py) each region is narrowed to its focus pixels, or kept
 * whole when it has too few (`FOCUS_SHARE`); the verdict still comes from the regions as found.
 */
export function judge(map: ScoreMap, threshold: number, minArea: number, focus: ArrayLike<number> | null = null): Judgement {
  const raw = thresholdMask(map, threshold);
  const { labels, areas } = labelRegions(raw, map.width, map.height, 8);
  const mask = new Uint8Array(raw.length);
  for (let i = 0; i < mask.length; i++) mask[i] = labels[i] > 0 && areas[labels[i]] >= minArea ? 1 : 0;
  const bboxes = focus ? narrow(map, labels, areas.length, mask, focus, minArea) : extractBBoxes(map, threshold, minArea);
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

/** A region narrows only to at least this share of the min area (same as in methods/base.py). */
const FOCUS_SHARE = 0.75;

/** Narrow each region of `mask` with enough `focus` pixels to them (in place); the boxes of what is left. */
function narrow(map: ScoreMap, labels: Int32Array, count: number, mask: Uint8Array, focus: ArrayLike<number>, minArea: number): BBox[] {
  const focused = new Int32Array(count);
  for (let i = 0; i < mask.length; i++) if (mask[i] && focus[i]) focused[labels[i]]++;
  const enough = Math.max(1, FOCUS_SHARE * minArea);
  const boxes = new Map<number, { x0: number; y0: number; x1: number; y1: number; area: number; max: number }>();
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const l = labels[i];
    if (focused[l] >= enough && !focus[i]) {
      mask[i] = 0;
      continue;
    }
    const x = i % map.width;
    const y = (i - x) / map.width;
    const b = boxes.get(l);
    if (!b) boxes.set(l, { x0: x, y0: y, x1: x, y1: y, area: 1, max: map.data[i] });
    else {
      b.x0 = Math.min(b.x0, x);
      b.x1 = Math.max(b.x1, x);
      b.y1 = Math.max(b.y1, y);
      b.area++;
      b.max = Math.max(b.max, map.data[i]);
    }
  }
  return [...boxes.values()]
    .map((b) => ({ x: b.x0, y: b.y0, w: b.x1 - b.x0 + 1, h: b.y1 - b.y0 + 1, area: b.area, maxScore: round6(b.max) }))
    .sort((a, b) => b.area - a.area || a.y - b.y || a.x - b.x);
}

/** Intersection over union of two binary masks; null when both are empty (as `iou` in methods/compare.py). */
export function iou(a: ArrayLike<number>, b: ArrayLike<number>): number | null {
  if (a.length !== b.length) throw new Error(`mask sizes differ: ${a.length} vs ${b.length}`);
  let inter = 0;
  let union = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] > 0;
    const y = b[i] > 0;
    if (x && y) inter++;
    if (x || y) union++;
  }
  return union === 0 ? null : inter / union;
}
