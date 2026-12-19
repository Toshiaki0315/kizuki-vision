/** Heatmap colours for anomaly scores (0 = dark blue, 1 = red). */

type RGB = [number, number, number];

// Perceptually ordered stops: navy → blue → cyan → yellow → red.
const STOPS: [number, RGB][] = [
  [0.0, [12, 18, 64]],
  [0.25, [32, 84, 196]],
  [0.5, [40, 190, 200]],
  [0.75, [250, 210, 60]],
  [1.0, [255, 40, 30]],
];

export function heatColor(value: number): RGB {
  const v = Number.isNaN(value) ? 0 : Math.min(1, Math.max(0, value));
  for (let i = 1; i < STOPS.length; i++) {
    const [p1, c1] = STOPS[i];
    if (v <= p1) {
      const [p0, c0] = STOPS[i - 1];
      const f = (v - p0) / (p1 - p0);
      return c0.map((c, k) => Math.round(c + (c1[k] - c) * f)) as RGB;
    }
  }
  return STOPS[STOPS.length - 1][1];
}

/** Opaque RGBA pixels (canvas ImageData layout) for a score map. */
export function renderHeatmap(scores: ArrayLike<number>): Uint8ClampedArray {
  const out = new Uint8ClampedArray(scores.length * 4);
  for (let i = 0; i < scores.length; i++) {
    const [r, g, b] = heatColor(scores[i]);
    out.set([r, g, b, 255], i * 4);
  }
  return out;
}

/** Copy of `rgba` with masked pixels blended toward red by `alpha`. */
export function renderOverlay(rgba: Uint8ClampedArray, mask: ArrayLike<number>, alpha = 0.5): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba);
  const tint: RGB = [255, 0, 0];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    for (let k = 0; k < 3; k++) out[i * 4 + k] = Math.round(rgba[i * 4 + k] * (1 - alpha) + tint[k] * alpha);
  }
  return out;
}
