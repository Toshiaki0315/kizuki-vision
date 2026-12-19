/** Typed client for the Python engine, reached through the Rust `engine_request` command. */

export type Localized<T = string> = { ja?: T; en?: T };

export interface MethodInfo {
  id: string;
  name: Localized;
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
  test: { name: string; expected: "OK" | "NG" | null }[];
}

export interface FitResult {
  method: string;
  width: number;
  height: number;
  auto_threshold: number;
  calibration: Record<string, unknown>;
  calibration_maps: number[][];
  fit_ms: number;
  cached: boolean;
}

export interface ImageResult {
  image: string;
  expected: "OK" | "NG" | null;
  /** Base64 PNG of the resized input. */
  input_png: string;
  anomaly_map: number[];
  gt_mask: number[] | null;
  inference_ms: number;
}

export interface AnalysisResult {
  fit: FitResult;
  images: ImageResult[];
  /** Width / height of the source images (the maps are square). */
  aspect?: number;
}

export type InvokeFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

export function createEngine(invoke: InvokeFn) {
  const request = <T>(payload: Record<string, unknown>) => invoke("engine_request", { payload }) as Promise<T>;
  return {
    projectRoot: () => invoke("project_root", undefined) as Promise<string>,
    listMethods: () => request<MethodInfo[]>({ cmd: "list_methods" }),
    listDatasets: (root: string) => request<DatasetInfo[]>({ cmd: "list_datasets", root }),
    openFolder: (path: string) => request<DatasetInfo[]>({ cmd: "open_folder", path }),
    analyzeAll: (method: string, dataset: string, size: number) =>
      request<AnalysisResult>({ cmd: "analyze_all", method, dataset, size }),
  };
}

export type Engine = ReturnType<typeof createEngine>;
