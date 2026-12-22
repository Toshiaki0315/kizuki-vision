/** Typed client for the Python engine, reached through the Rust `engine_request` command. */
import type { EnvStatus } from "./setup";

export type Localized<T = string> = { ja?: T; en?: T };

/** Preprocessing the engine applies to every image (and mask) before a method sees it. */
export type Preprocess = "none" | "align";
export const PREPROCESSING: readonly Preprocess[] = ["none", "align"];

/** How a dataset is analysed: `size` is the long side of the analysis image in pixels. */
export interface AnalysisOptions {
  size: number;
  preprocess: Preprocess;
  /** Training images to leave out of the fit (sorted). */
  exclude?: string[];
}

export interface MethodInfo {
  id: string;
  name: Localized;
  /** A few words on what the method is good for. */
  tag?: Localized;
  summary: Localized;
  algorithm: Localized;
  pros: Localized<string[]>;
  cons: Localized<string[]>;
  default_params: Record<string, unknown>;
}

export interface DatasetInfo {
  name: string;
  path: string;
  train_count: number;
  has_ground_truth: boolean;
  /** Files in ground_truth/ that no test image has the name of: not used. */
  unmatched_masks?: string[];
  test: { name: string; expected: "OK" | "NG" | null }[];
}

export interface FitResult {
  method: string;
  width: number;
  height: number;
  auto_threshold: number;
  calibration: Record<string, unknown>;
  /** Held-out normal maps, row-major width x height. */
  calibration_maps: ArrayLike<number>[];
  /** Training images behind `calibration_maps`, same order; null from an older engine. */
  train_names: string[] | null;
  /** Training images left out of the fit. */
  excluded: string[];
  /** Left-out images scored by this model (which never saw them), same order as `excluded`. */
  excluded_maps: ArrayLike<number>[];
  fit_ms: number;
  cached: boolean;
  /** How the CNN methods narrow their regions (methods/refine.py); null for the others. */
  refine?: RefineInfo | null;
}

/** The pixel-level method a CNN method narrows its regions with, chosen on synthetic defects. */
export interface RefineInfo {
  /** Its method id; null: the regions are shown as found (no method did better). */
  method: string | null;
  /** Mean IoU on the synthetic defects: "none" (as found) and every method tried. */
  scores: Record<string, number>;
}

/** Where the most anomalous place of an image was compared with a normal one. Boxes are [x, y, w, h] in map pixels. */
export interface NearestNormal {
  /** File name of the training image. */
  image: string;
  /** The place in the training image. */
  box: [number, number, number, number];
  /** The place in the test image. */
  at: [number, number, number, number];
}

export interface ImageResult {
  image: string;
  expected: "OK" | "NG" | null;
  /** Base64 PNG of the resized input. */
  input_png: string;
  anomaly_map: ArrayLike<number>;
  gt_mask: ArrayLike<number> | null;
  /** Pixels each defect region narrows to (CNN methods); null: shown as found. */
  focus_mask?: ArrayLike<number> | null;
  /** The normal image it was compared with; null: none stands out, or the method uses all of them at once. */
  nearest?: NearestNormal | null;
  inference_ms: number;
}

/** A training image as the engine analyses it (resized, preprocessed). */
export interface TrainImage {
  image: string;
  /** Base64 PNG. */
  input_png: string;
}

export interface AnalysisResult {
  fit: FitResult;
  images: ImageResult[];
  /** Width / height of the source images. */
  aspect?: number;
  /** Pixel AUROC against the ground-truth masks (null without masks); threshold free. */
  pixel_auroc?: number | null;
  /** What scores compare with: the closest place of one normal image, or all of them place by place or by colour. */
  compares?: "nearest" | "position" | "color";
  /** Base64 PNGs of the training images named in `nearest`, by file name. */
  normal_png?: Record<string, string>;
  /** Base64 PNG of the average training image ("position" methods only). */
  mean_png?: string | null;
}

type Wire<T, K extends keyof T, V> = Omit<T, K> & { [P in K]: V };
interface AnalysisWire {
  fit: Omit<FitResult, "calibration_maps" | "train_names" | "excluded" | "excluded_maps"> & {
    calibration_maps: string[];
    train_names?: string[];
    excluded?: string[];
    excluded_maps?: string[];
  };
  images: (Wire<ImageResult, "anomaly_map" | "gt_mask", string | null> & { focus_mask?: string | null })[];
  aspect?: number;
  pixel_auroc?: number | null;
  compares?: "nearest" | "position" | "color";
  normal_png?: Record<string, string>;
  /** Base64 PNG of the average training image ("position" methods only). */
  mean_png?: string | null;
  encoding?: { map: string; mask: string };
}

function bytes(base64: string): Uint8Array {
  const bin = atob(base64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Base64 little-endian uint16 (0..65535) to scores 0..1. */
export function decodeMap(base64: string): Float32Array {
  const b = bytes(base64);
  const view = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const out = new Float32Array(b.byteLength >> 1);
  for (let i = 0; i < out.length; i++) out[i] = view.getUint16(i * 2, true) / 65535;
  return out;
}

/** Base64 uint8 mask. */
export function decodeMask(base64: string): Uint8Array {
  return bytes(base64);
}

function decodeFit(fit: AnalysisWire["fit"]): FitResult {
  return {
    ...fit,
    calibration_maps: fit.calibration_maps.map(decodeMap),
    train_names: fit.train_names ?? null,
    excluded: fit.excluded ?? [],
    excluded_maps: (fit.excluded_maps ?? []).map(decodeMap),
    refine: fit.refine ?? null,
  };
}

function decodeAnalysis(wire: AnalysisWire): AnalysisResult {
  const enc = wire.encoding;
  if (enc?.map !== "u16le-base64" || enc?.mask !== "u8-base64") {
    throw new Error(`Unsupported map encoding from the engine: ${JSON.stringify(enc)}`);
  }
  return {
    fit: decodeFit(wire.fit),
    images: wire.images.map((im) => ({
      ...im,
      anomaly_map: decodeMap(im.anomaly_map as string),
      gt_mask: im.gt_mask === null ? null : decodeMask(im.gt_mask),
      focus_mask: im.focus_mask ? decodeMask(im.focus_mask) : null,
    })),
    aspect: wire.aspect,
    pixel_auroc: wire.pixel_auroc ?? null,
    compares: wire.compares,
    normal_png: wire.normal_png,
    mean_png: wire.mean_png ?? null,
  };
}

/** A file to export: UTF-8 text or base64-encoded bytes, at a path inside the export folder. */
export type ExportFile = { path: string; text: string } | { path: string; base64: string };

export type InvokeFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

function analysisArgs(method: string, dataset: string, opts: AnalysisOptions) {
  return {
    method,
    dataset,
    size: opts.size,
    preprocess: opts.preprocess,
    ...(opts.exclude?.length ? { exclude: opts.exclude } : {}),
  };
}

export function createEngine(invoke: InvokeFn) {
  const request = <T>(payload: Record<string, unknown>) => invoke("engine_request", { payload }) as Promise<T>;
  return {
    projectRoot: () => invoke("project_root", undefined) as Promise<string>,
    /** Is Python ready for the engine? A failing check is reported, not thrown. */
    environment: (): Promise<EnvStatus> =>
      (invoke("environment_check", undefined) as Promise<EnvStatus>).catch((e) => ({
        ready: false,
        problem: "check_failed",
        python: "",
        python_version: null,
        min_python: null,
        missing: [],
        detail: String(e),
        setup_command: "make setup-py",
      })),
    /** How many analyses the backend runs at once (1 if it cannot tell). */
    workers: async (): Promise<number> => {
      const n = await invoke("engine_workers", undefined).catch(() => 1);
      return typeof n === "number" && Number.isInteger(n) && n >= 1 ? n : 1;
    },
    /** Make a new folder `<dir>/<name>` (suffixed when taken) to export into; resolves to its path. */
    exportCreate: (dir: string, name: string) => invoke("export_create", { dir, name }) as Promise<string>,
    /** Write new files into a folder made by `exportCreate`; never overwrites. */
    exportWrite: (folder: string, files: ExportFile[]) => invoke("export_write", { folder, files }) as Promise<number>,
    /** Remove an unfinished export folder (only what was written into it); resolves to whether it is gone. */
    exportDiscard: async (folder: string): Promise<boolean> => (await invoke("export_discard", { folder })) === true,
    /** Show a folder made by `exportCreate` in Finder. */
    exportReveal: async (folder: string): Promise<void> => {
      await invoke("export_reveal", { folder });
    },
    listMethods: () => request<MethodInfo[]>({ cmd: "list_methods" }),
    listDatasets: (root: string) => request<DatasetInfo[]>({ cmd: "list_datasets", root }),
    openFolder: (path: string) => request<DatasetInfo[]>({ cmd: "open_folder", path }),
    /** Training images in the order of a fit's `calibration_maps`. */
    trainImages: async (dataset: string, opts: AnalysisOptions) =>
      (
        await request<{ images: TrainImage[] }>({
          cmd: "train_images",
          dataset,
          size: opts.size,
          preprocess: opts.preprocess,
        })
      ).images,
    analyzeAll: async (method: string, dataset: string, opts: AnalysisOptions) =>
      decodeAnalysis(await request<AnalysisWire>({ cmd: "analyze_all", ...analysisArgs(method, dataset, opts) })),
    /** Fit only (no test images): the held-out maps of a what-if exclusion. Cached by the engine. */
    fit: async (method: string, dataset: string, opts: AnalysisOptions) =>
      decodeFit(await request<AnalysisWire["fit"]>({ cmd: "fit", ...analysisArgs(method, dataset, opts) })),
  };
}

export type Engine = ReturnType<typeof createEngine>;
