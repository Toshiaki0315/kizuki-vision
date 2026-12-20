/** Writing an export: a new folder, the tables, then the images a few at a time; nothing half-written left behind. */
import type { Engine, ExportFile } from "../lib/engine";
import { imageFileName } from "../lib/exporter";
import type { ImageEvaluation } from "../lib/session";
import { decodePng, exportImagePng } from "./draw";
import type { Tr } from "./parts";

/** Exported images sent to the backend per request. */
export const EXPORT_BATCH = 8;

export interface ExportJob {
  /** The folder the user picked; the export goes into a new folder inside it. */
  dir: string;
  folderName: string;
  tables: ExportFile[];
  /** How many images to write, and image `i` as a file. */
  images: number;
  image: (i: number) => Promise<ExportFile>;
}

export type ExportOutcome =
  | { ok: true; folder: string }
  /** `folder` is null when none was made; `discarded` whether the half-written one is gone. */
  | { ok: false; error: string; folder: string | null; discarded: boolean };

export async function runExport(
  engine: Pick<Engine, "exportCreate" | "exportWrite" | "exportDiscard">,
  job: ExportJob,
  onProgress: (done: number) => void,
): Promise<ExportOutcome> {
  let folder: string | null = null;
  try {
    onProgress(0);
    folder = await engine.exportCreate(job.dir, job.folderName);
    await engine.exportWrite(folder, job.tables);
    for (let start = 0; start < job.images; start += EXPORT_BATCH) {
      const end = Math.min(job.images, start + EXPORT_BATCH);
      const batch: ExportFile[] = [];
      for (let i = start; i < end; i++) batch.push(await job.image(i));
      await engine.exportWrite(folder, batch);
      onProgress(end);
    }
    return { ok: true, folder };
  } catch (e) {
    // Leave no half-written folder behind to be mistaken for a finished export.
    const discarded = folder !== null && (await engine.exportDiscard(folder).catch(() => false));
    return { ok: false, error: String(e), folder, discarded };
  }
}

/** The message for a failed export: what failed, and what became of its folder. */
export function failureMessage(t: Tr, o: Extract<ExportOutcome, { ok: false }>): string {
  const failed = t("exportFailed", { error: o.error });
  if (o.folder === null) return failed;
  return `${failed} ${o.discarded ? t("exportDiscarded") : t("exportLeft", { path: o.folder })}`;
}

export interface ImageCaption {
  score: number;
  method: string;
  threshold: number;
}

/** Test image `i` of `total` as a PNG: input, heatmap and detection side by side under a caption. */
export async function imageFile(t: Tr, e: ImageEvaluation, i: number, total: number, c: ImageCaption, aspect: number): Promise<ExportFile> {
  const input = await decodePng(e.image.input_png);
  const caption = t("exportCaption", {
    image: e.image.image,
    verdict: e.judgement.label,
    expected: e.image.expected ?? t("na"),
    score: c.score.toFixed(3),
    method: c.method,
    threshold: c.threshold.toFixed(3),
  });
  return {
    path: imageFileName(i, e.image.image, total),
    base64: exportImagePng(input, e.image.anomaly_map, e.judgement.mask, e.judgement.bboxes, e.image.gt_mask, caption, aspect),
  };
}
