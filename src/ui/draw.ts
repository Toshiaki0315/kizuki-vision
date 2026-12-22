/** Canvas rendering for the three inspection views. */
import type { BBox } from "../lib/analysis";
import { renderHeatmap, renderOverlay } from "../lib/colormap";
import { scoreHistogram } from "../lib/histogram";

export const VIEW_SIZE = 320;

/** Canvas size for a source image of the given width / height (the analysis maps are square). */
export function viewSize(aspect = 1): { w: number; h: number } {
  return aspect >= 1 ? { w: VIEW_SIZE, h: Math.round(VIEW_SIZE / aspect) } : { w: Math.round(VIEW_SIZE * aspect), h: VIEW_SIZE };
}

const pixelCache = new Map<string, Promise<ImageData>>();

/** Decode a base64 PNG to RGBA pixels (cached by content). */
export function decodePng(base64: string): Promise<ImageData> {
  let p = pixelCache.get(base64);
  if (!p) {
    p = new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.width;
        c.height = img.height;
        const ctx = c.getContext("2d")!;
        ctx.drawImage(img, 0, 0);
        resolve(ctx.getImageData(0, 0, img.width, img.height));
      };
      img.onerror = reject;
      img.src = `data:image/png;base64,${base64}`;
    });
    pixelCache.set(base64, p);
  }
  return p;
}

function blit(canvas: HTMLCanvasElement, pixels: Uint8ClampedArray, width: number, height: number, aspect: number) {
  const src = document.createElement("canvas");
  src.width = width;
  src.height = height;
  src.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(pixels), width, height), 0, 0);
  const { w, h } = viewSize(aspect);
  canvas.width = w;
  canvas.height = h;
  canvas.style.aspectRatio = `${w} / ${h}`;
  const ctx = canvas.getContext("2d")!;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(src, 0, 0, w, h);
  return ctx;
}

export function drawInput(canvas: HTMLCanvasElement, input: ImageData, aspect = 1) {
  blit(canvas, input.data, input.width, input.height, aspect);
}

/** `input` with the place `box` ([x, y, w, h] in its pixels) framed. */
export function drawPlace(canvas: HTMLCanvasElement, input: ImageData, box: readonly [number, number, number, number], aspect = 1) {
  const ctx = blit(canvas, input.data, input.width, input.height, aspect);
  const sx = canvas.width / input.width;
  const sy = canvas.height / input.height;
  ctx.strokeStyle = "#4fd8ff";
  ctx.lineWidth = 4;
  ctx.strokeRect(box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy);
}

export function drawHeatmap(canvas: HTMLCanvasElement, scores: ArrayLike<number>, width: number, height: number, aspect = 1) {
  blit(canvas, renderHeatmap(scores), width, height, aspect);
}

export function drawDetected(
  canvas: HTMLCanvasElement,
  input: ImageData,
  mask: ArrayLike<number>,
  bboxes: BBox[],
  gtMask: ArrayLike<number> | null,
  aspect = 1,
) {
  const { width, height } = input;
  const ctx = blit(canvas, renderOverlay(input.data, mask, 0.45), width, height, aspect);
  const sx = canvas.width / width;
  const sy = canvas.height / height;
  if (gtMask) {
    // Ground truth as a dashed green outline around each GT pixel edge.
    ctx.strokeStyle = "#3fd07a";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    const at = (x: number, y: number) => x >= 0 && y >= 0 && x < width && y < height && gtMask[y * width + x] > 0;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        if (!at(x, y)) continue;
        if (!at(x, y - 1)) (ctx.moveTo(x * sx, y * sy), ctx.lineTo((x + 1) * sx, y * sy));
        if (!at(x, y + 1)) (ctx.moveTo(x * sx, (y + 1) * sy), ctx.lineTo((x + 1) * sx, (y + 1) * sy));
        if (!at(x - 1, y)) (ctx.moveTo(x * sx, y * sy), ctx.lineTo(x * sx, (y + 1) * sy));
        if (!at(x + 1, y)) (ctx.moveTo((x + 1) * sx, y * sy), ctx.lineTo((x + 1) * sx, (y + 1) * sy));
      }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.strokeStyle = "#ffd23c";
  ctx.lineWidth = 2;
  ctx.font = "12px -apple-system, sans-serif";
  ctx.fillStyle = "#ffd23c";
  for (const b of bboxes) {
    ctx.strokeRect(b.x * sx, b.y * sy, b.w * sx, b.h * sy);
    ctx.fillText(b.maxScore.toFixed(2), b.x * sx + 3, Math.max(12, b.y * sy - 4));
  }
}

/** Plot area of the score-distribution chart, in CSS pixels of the canvas. */
export const HIST_PAD = { left: 28, right: 10, top: 10, bottom: 20 };

export interface HistogramView {
  normal: number[];
  defect: number[];
  threshold: number;
  auto: number;
  /** Score of the selected image, marked under the axis. */
  selected: number | null;
  /** Outlier line of the training-image check (orange, dashed). */
  fence?: number | null;
}

/** Overlaid histograms of normal (green) and defective (red) image scores with the threshold line. */
export function drawHistogram(canvas: HTMLCanvasElement, view: HistogramView, bins = 20) {
  const cssW = canvas.clientWidth || 400;
  const cssH = canvas.clientHeight || 130;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  const { left, right, top, bottom } = HIST_PAD;
  const w = cssW - left - right;
  const h = cssH - top - bottom;
  const hist = scoreHistogram({ normal: view.normal, defect: view.defect }, bins);
  const yMax = Math.max(1, hist.max);
  const x = (v: number) => left + v * w;

  // Axes and labels.
  ctx.strokeStyle = "#3a4350";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, top + h + 0.5);
  ctx.lineTo(left + w, top + h + 0.5);
  ctx.stroke();
  ctx.fillStyle = "#8b95a3";
  ctx.font = "10px sans-serif";
  ctx.textAlign = "center";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) ctx.fillText(String(v), x(v), top + h + 13);
  ctx.textAlign = "right";
  ctx.fillText(String(yMax), left - 4, top + 8);
  ctx.fillText("0", left - 4, top + h);

  // Bars: both groups share a bin, side by side.
  const binW = w / bins;
  const groups: [number[], string][] = [
    [hist.counts.normal, "rgba(63, 185, 80, 0.85)"],
    [hist.counts.defect, "rgba(248, 81, 73, 0.85)"],
  ];
  groups.forEach(([counts, color], g) => {
    ctx.fillStyle = color;
    counts.forEach((c, i) => {
      if (c === 0) return;
      const bh = (c / yMax) * h;
      ctx.fillRect(left + i * binW + 1 + (g * (binW - 2)) / 2, top + h - bh, (binW - 2) / 2, bh);
    });
  });

  if (view.fence !== undefined && view.fence !== null) {
    ctx.setLineDash([6, 3]);
    ctx.strokeStyle = "#ffa657";
    ctx.lineWidth = 1.5;
    const fx = x(Math.min(1, Math.max(0, view.fence)));
    ctx.beginPath();
    ctx.moveTo(fx, top);
    ctx.lineTo(fx, top + h);
    ctx.stroke();
    ctx.lineWidth = 1;
  }

  // Auto threshold (dotted) and current threshold (solid).
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = "#8b95a3";
  ctx.beginPath();
  ctx.moveTo(x(view.auto), top);
  ctx.lineTo(x(view.auto), top + h);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#e6edf3";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x(view.threshold), top);
  ctx.lineTo(x(view.threshold), top + h);
  ctx.stroke();

  if (view.selected !== null) {
    // Above the plot, pointing down at the selected image's score.
    const sx = x(Math.min(1, Math.max(0, view.selected)));
    ctx.fillStyle = "#58a6ff";
    ctx.beginPath();
    ctx.moveTo(sx, top + 1);
    ctx.lineTo(sx - 4, top - 6);
    ctx.lineTo(sx + 4, top - 6);
    ctx.closePath();
    ctx.fill();
  }
}

/** Where the three views go in an exported image: side by side under a caption line. */
export function exportLayout(aspect = 1) {
  const panel = viewSize(aspect);
  const gap = 8;
  const caption = 26;
  return {
    panel,
    gap,
    caption,
    xs: [0, 1, 2].map((i) => gap + i * (panel.w + gap)),
    y: caption,
    width: 3 * panel.w + 4 * gap,
    height: caption + panel.h + gap,
  };
}

/** Input, heatmap and detection side by side with a caption, as base64 PNG (no data: prefix). */
export function exportImagePng(
  input: ImageData,
  scores: ArrayLike<number>,
  mask: ArrayLike<number>,
  bboxes: BBox[],
  gtMask: ArrayLike<number> | null,
  caption: string,
  aspect = 1,
): string {
  const views = [0, 1, 2].map(() => document.createElement("canvas"));
  drawInput(views[0], input, aspect);
  drawHeatmap(views[1], scores, input.width, input.height, aspect);
  drawDetected(views[2], input, mask, bboxes, gtMask, aspect);
  const l = exportLayout(aspect);
  const out = document.createElement("canvas");
  out.width = l.width;
  out.height = l.height;
  const ctx = out.getContext("2d")!;
  ctx.fillStyle = "#14161b";
  ctx.fillRect(0, 0, l.width, l.height);
  ctx.fillStyle = "#e6e8ee";
  ctx.font = "13px -apple-system, 'Hiragino Sans', sans-serif";
  ctx.textBaseline = "middle";
  ctx.fillText(caption, l.gap, l.caption / 2, l.width - 2 * l.gap);
  views.forEach((v, i) => ctx.drawImage(v, l.xs[i], l.y));
  return out.toDataURL("image/png").replace(/^data:image\/png;base64,/, "");
}
