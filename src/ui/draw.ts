/** Canvas rendering for the three inspection views. */
import type { BBox } from "../lib/analysis";
import { renderHeatmap, renderOverlay } from "../lib/colormap";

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
