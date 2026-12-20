// @vitest-environment jsdom
/**
 * The App driven through its DOM, against a fake engine: the flows that clicks
 * go through (lists, the training-image and label checks, leaving images out).
 * Canvas drawing is stubbed; jsdom has no 2D context.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AnalysisOptions, AnalysisResult, DatasetInfo, Engine, FitResult, MethodInfo } from "../lib/engine";

vi.mock("./draw", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./draw")>()),
  // jsdom never loads images: hand back blank pixels at once.
  decodePng: () => Promise.resolve(new ImageData(new Uint8ClampedArray(W * W * 4), W, W)),
}));

const { App } = await import("./app");

// --- synthetic analyses --------------------------------------------------------

const W = 16;
const flat = (v: number) => new Float32Array(W * W).fill(v);
/** Flat `base` with a 6x6 square of `hot` (36 px, above the 20 px min area). */
function spot(base: number, hot: number) {
  const m = flat(base);
  for (let y = 4; y < 10; y++) for (let x = 4; x < 10; x++) m[y * W + x] = hot;
  return m;
}

const TRAIN = ["ok_0.png", "ok_1.png", "ok_2.png", "ok_3.png", "ok_4.png", "ok_5.png"];
/** ok_5.png is a defective part that slipped into the training set. */
const trainMap = (name: string) => (name === "ok_5.png" ? spot(0.2, 0.9) : flat(0.2 + 0.01 * TRAIN.indexOf(name)));

/** ng_2.png is a normal part labelled ng_ by mistake. */
const TEST: [string, "OK" | "NG", Float32Array][] = [
  ["ng_0.png", "NG", spot(0.1, 0.85)],
  ["ng_1.png", "NG", spot(0.1, 0.8)],
  ["ng_2.png", "NG", flat(0.1)],
  ["ok_0.png", "OK", flat(0.1)],
  ["ok_1.png", "OK", flat(0.15)],
];

const METHODS = ["padim_lite", "patchcore_cnn", "pca_patch"];
const methodInfo = (id: string): MethodInfo => ({
  id,
  name: { ja: `手法 ${id}`, en: `Method ${id}` },
  summary: {},
  algorithm: {},
  pros: {},
  cons: {},
  default_params: {},
});

const DATASET: DatasetInfo = {
  name: "基板配線",
  path: "/p/samples/基板配線",
  train_count: TRAIN.length,
  has_ground_truth: false,
  test: TEST.map(([name, expected]) => ({ name, expected })),
};
/** A second dataset with the same synthetic images. */
const OTHER: DatasetInfo = { ...DATASET, name: "織物", path: "/p/samples/織物" };

function fitFor(method: string, opts: AnalysisOptions): FitResult {
  const excluded = opts.exclude ?? [];
  const kept = TRAIN.filter((n) => !excluded.includes(n));
  return {
    method,
    width: W,
    height: W,
    auto_threshold: 0.5,
    calibration: { strategy: "loo" },
    calibration_maps: kept.map(trainMap),
    train_names: kept,
    excluded,
    excluded_maps: excluded.map(trainMap),
    fit_ms: 1,
    cached: false,
  };
}

function fakeEngine() {
  const analyzeAll = vi.fn(
    async (method: string, _dataset: string, opts: AnalysisOptions): Promise<AnalysisResult> => ({
      fit: fitFor(method, opts),
      images: TEST.map(([image, expected, map]) => ({
        image,
        expected,
        input_png: "",
        anomaly_map: map,
        gt_mask: null,
        inference_ms: 1,
      })),
      aspect: 1,
      pixel_auroc: null,
    }),
  );
  const engine = {
    environment: vi.fn(async () => ({ ready: true })),
    projectRoot: vi.fn(async () => "/p"),
    workers: vi.fn(async () => 2),
    listMethods: vi.fn(async () => METHODS.map(methodInfo)),
    listDatasets: vi.fn(async () => [DATASET, OTHER]),
    openFolder: vi.fn(async () => [DATASET]),
    trainImages: vi.fn(async () => TRAIN.map((image) => ({ image, input_png: "" }))),
    analyzeAll,
    fit: vi.fn(async (method: string, _d: string, opts: AnalysisOptions) => fitFor(method, opts)),
    exportCreate: vi.fn(async (dir: string, name: string) => `${dir}/${name}`),
    exportWrite: vi.fn(async (_folder: string, files: { path: string }[]) => files.length),
    exportDiscard: vi.fn(async () => true),
    exportReveal: vi.fn(),
  };
  return engine;
}

// --- DOM helpers -----------------------------------------------------------------

/** Let pending promises (fake engine calls, renders) run. */
async function settle() {
  for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0));
}

function button(text: string): HTMLButtonElement {
  const found = [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === text);
  if (!found) throw new Error(`No button "${text}"`);
  return found;
}

async function click(text: string) {
  button(text).click();
  await settle();
}

/** The left list's rows as "name | middle | right". */
const rows = () =>
  [...document.querySelectorAll(".image-list .image-item")].map((b) =>
    [...b.children].map((c) => c.textContent?.replace(/\u200b/g, "").trim()).join(" | "),
  );

/** Metrics panel as label -> value. */
function metrics(): Record<string, string> {
  const out: Record<string, string> = {};
  const dts = [...document.querySelectorAll(".metrics dt")];
  for (const dt of dts) out[dt.textContent!.trim()] = (dt.nextElementSibling?.textContent ?? "").trim();
  return out;
}

async function startApp(pickFolder: () => Promise<string | null> = async () => null) {
  const engine = fakeEngine();
  const host = document.createElement("div");
  document.body.replaceChildren(host);
  await new App(host, engine as unknown as Engine, pickFolder).start();
  await settle();
  return engine;
}

/** Storage in memory (newer Node versions shadow jsdom's localStorage with an unusable one). */
class MemoryStorage {
  private items = new Map<string, string>();
  get length() {
    return this.items.size;
  }
  key(i: number) {
    return [...this.items.keys()][i] ?? null;
  }
  getItem(k: string) {
    return this.items.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.items.set(k, String(v));
  }
  removeItem(k: string) {
    this.items.delete(k);
  }
  clear() {
    this.items.clear();
  }
}

beforeEach(() => {
  vi.stubGlobal("localStorage", new MemoryStorage());
  // jsdom has no 2D canvas: every drawing call is a no-op.
  const ctx = new Proxy(
    {},
    {
      get: (_t, prop) =>
        prop === "getImageData" || prop === "createImageData"
          ? (_x: number, _y: number, w = 1, h = 1) => new ImageData(new Uint8ClampedArray(w * h * 4), w, h)
          : prop === "measureText"
            ? () => ({ width: 0 })
            : () => undefined,
      set: () => true,
    },
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as unknown as CanvasRenderingContext2D);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

if (typeof ImageData === "undefined") {
  (globalThis as { ImageData?: unknown }).ImageData = class {
    constructor(
      public data: Uint8ClampedArray,
      public width: number,
      public height: number,
    ) {}
  };
}

// --- tests -------------------------------------------------------------------------

describe("App", () => {
  it("analyses the preferred dataset and lists the test images with verdicts", async () => {
    const engine = await startApp();
    expect(engine.analyzeAll).toHaveBeenCalledWith("padim_lite", DATASET.path, { size: 64, preprocess: "none", exclude: [] });
    expect(rows().map((r) => r.split(" | ")[0])).toEqual(TEST.map(([n]) => n));
    // The bad training image pushes the auto threshold above every defect: all OK.
    expect(rows()[0]).toContain("OK");
  });

  it("defaults the allowed false-positive rate to 2%", async () => {
    await startApp();
    const select = document.querySelector<HTMLSelectElement>('select[aria-label="許容誤検出率"]')!;
    expect(select.selectedOptions[0].textContent).toBe("2%");
  });

  it("ranks the training images and flags the outlier", async () => {
    const engine = await startApp();
    await click("学習画像の点検");
    expect(engine.trainImages).toHaveBeenCalledTimes(1);
    expect(rows()[0]).toBe("ok_5.png | 0.900 | 要確認");
    expect(rows().filter((r) => r.endsWith("要確認"))).toHaveLength(1);
    expect(document.querySelector(".image-item.selected")?.textContent).toContain("ok_5.png");
    expect(metrics()["自動閾値を決めている"]).toBe("はい");
    expect(metrics()["スコアの順位"]).toBe("1 / 6");
    // Back and forth: the images are fetched once.
    await click("評価画像");
    await click("学習画像の点検");
    expect(engine.trainImages).toHaveBeenCalledTimes(1);
  });

  it("computes the auto threshold without an image exactly, on request", async () => {
    const engine = await startApp();
    await click("学習画像の点検");
    await click("計算する");
    expect(engine.fit).toHaveBeenCalledWith("padim_lite", DATASET.path, { size: 64, preprocess: "none", exclude: ["ok_5.png"] });
    expect(metrics()["外したときの自動閾値"]).toBe("0.900 → 0.240"); // ok_4.png (0.24) sets it then
  });

  it("leaves a training image out, remembers it and puts it back", async () => {
    const engine = await startApp();
    await click("学習画像の点検");
    await click("この画像を学習から外す");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", DATASET.path, {
      size: 64,
      preprocess: "none",
      exclude: ["ok_5.png"],
    });
    expect(JSON.parse(localStorage.getItem(`kizuki.exclude:${DATASET.path}`)!)).toEqual(["ok_5.png"]);
    expect(rows().at(-1)).toBe("ok_5.png | 0.900 | 除外中");
    expect(document.querySelector(".exclusion-note")?.textContent).toContain("1 枚");
    // The left-out image stays selected; its verdict uses the new, lower threshold.
    expect(metrics()["状態"]).toBe("学習から外しています");
    expect(metrics()["判定"]).toBe("NG");
    // The test images are judged by the new fit too.
    await click("評価画像");
    expect(rows()[0]).toContain("NG");

    const calls = engine.analyzeAll.mock.calls.length;
    await click("すべて戻す");
    expect(engine.analyzeAll.mock.calls.length).toBe(calls); // the full fit was cached
    expect(document.querySelector(".exclusion-note")).toBeNull();
    expect(JSON.parse(localStorage.getItem(`kizuki.exclude:${DATASET.path}`)!)).toEqual([]);
  });

  it("checks the training images with every method once they are compared", async () => {
    const engine = await startApp();
    await click("学習画像の点検");
    await click("全手法");
    expect(document.querySelector(".need-compare")?.textContent).toContain("全手法で比較すると");
    await click("全手法で比較する");
    expect(engine.analyzeAll.mock.calls.map((c) => c[0]).sort()).toEqual([...METHODS].sort());
    expect(document.querySelector(".need-compare")).toBeNull();
    expect(rows()[0]).toBe("ok_5.png | 3/3 | 要確認");
    expect(metrics()["要確認とした手法"]).toContain("(3/3)");
    await click("この手法");
    expect(rows()[0]).toBe("ok_5.png | 0.900 | 要確認");
  });

  it("checks the test labels against the methods' verdicts", async () => {
    await startApp();
    await click("ラベルの点検");
    expect(rows()).toEqual([]);
    await click("全手法で比較する");
    // With ok_5.png in the training set every method misses ng_0 and ng_1 too, but they still
    // score well above a typical normal part: only ng_2.png, which looks like one, is in doubt.
    expect(rows()[0]).toBe("ng_2.png | NG | 要確認 3/3");
    expect(rows().filter((r) => r.includes("要確認"))).toHaveLength(1);

    // Without it, only the normal part labelled ng_ by mistake remains.
    await click("学習画像の点検");
    await click("この画像を学習から外す");
    await click("ラベルの点検");
    await click("全手法で比較する");
    expect(rows()[0]).toBe("ng_2.png | NG | 要確認 3/3");
    expect(rows().filter((r) => r.includes("要確認"))).toHaveLength(1);
    expect(metrics()["考えられること"]).toContain("正常品に ng_ を付けた間違い");
    expect(document.querySelector(".view-title, .center h2")?.textContent).toContain("ng_2.png");
  });

  it("tallies from the analysed methods and offers to compare the rest", async () => {
    const engine = await startApp();
    // Two methods analysed: enough to tally, with a note for the third.
    document.querySelector<HTMLInputElement>('.method input[value="patchcore_cnn"]')!.click();
    await settle();
    await click("ラベルの点検");
    expect(document.querySelector(".need-compare.partial")?.textContent).toContain("2/3 手法の結果で集計しています");
    expect(rows()[0]).toContain("2/2");
    await click("残りの手法も比較する");
    expect(engine.analyzeAll.mock.calls.map((c) => c[0])).toContain("pca_patch");
    expect(document.querySelector(".need-compare")).toBeNull();
  });

  it("shows the 95% range of the rates", async () => {
    await startApp();
    expect(metrics()["正解率"]).toMatch(/^40\.0% \(2\/5\)95% 区間 \d+–\d+%$/);
    expect(metrics()["検出率 (Recall)"]).toContain("95% 区間 0–56%"); // 0 of 3
  });

  it("re-judges every image when the threshold slider moves, and goes back to auto", async () => {
    await startApp();
    const slider = document.querySelector<HTMLInputElement>('input[type="range"][max="1"]')!;
    slider.value = "0.5";
    slider.dispatchEvent(new Event("input"));
    await settle();
    expect(rows()[0]).toContain("NG"); // ng_0 (0.85) is found now
    expect(metrics()["検出率 (Recall)"]).toMatch(/^66\.7%/);
    await click("自動閾値に戻す");
    expect(rows()[0]).toMatch(/\| OK \|/);
  });

  it("compares every method with intervals and shades the ones the test images cannot tell apart", async () => {
    await startApp();
    await click("残り 2 手法を解析"); // the method shown first is already in the table
    const table = document.querySelector(".compare-table")!;
    expect(table.querySelectorAll("tbody tr")).toHaveLength(3);
    expect(table.querySelector("tbody td .ci")?.textContent).toMatch(/^\d+–\d+%$/);
    [...table.querySelectorAll("th")].find((th) => th.textContent?.startsWith("正解率"))!.click();
    await settle();
    // Same synthetic results for all three: none can be told apart from the top one.
    expect(document.querySelectorAll(".compare-table tr.tie-best")).toHaveLength(3);
    expect(document.querySelector(".tie-note")?.textContent).toContain("重なる 2 手法");
    // All three equally accurate and fast: the first by id, already in use.
    const rec = document.querySelector(".recommend")!;
    expect(rec.textContent).toContain("おすすめ: 手法 padim_lite");
    expect(rec.textContent).toContain("選択中の手法です");
    // Picking another method in the table marks it there at once.
    [...document.querySelectorAll<HTMLElement>(".compare-table tbody tr")].find((tr) => tr.textContent?.includes("pca_patch"))!.click();
    await settle();
    expect(document.querySelector(".compare-table tr.selected")?.textContent).toContain("pca_patch");
    expect(document.querySelector(".recommend button")?.textContent).toBe("この手法にする");
  });

  it("exports the tables, the checks among them, into a new folder", async () => {
    const engine = await startApp(async () => "/out");
    // Tables only: jsdom cannot encode the PNGs.
    const withImages = [...document.querySelectorAll("label")].find((l) => l.textContent?.includes("画像も保存"))!;
    withImages.querySelector("input")!.click();
    await click("フォルダを選んで書き出す");
    expect(engine.exportCreate).toHaveBeenCalledWith("/out", expect.stringMatching(/^基板配線_padim_lite_/));
    const files = engine.exportWrite.mock.calls.flatMap((c) => c[1] as { path: string; text?: string }[]);
    expect(files.map((f) => f.path)).toEqual(["images.csv", "comparison.csv", "settings.csv", "training_check.csv"]);
    const training = files.find((f) => f.path === "training_check.csv")!.text!;
    expect(training.split("\r\n")[1]).toMatch(/^"?ok_5\.png"?,0\.9,1,"?はい"?/);

    // Once every method is compared, the label check comes along.
    await click("残り 2 手法を解析"); // the method shown first is already in the table
    engine.exportWrite.mockClear();
    await click("フォルダを選んで書き出す");
    const again = engine.exportWrite.mock.calls.flatMap((c) => c[1] as { path: string; text?: string }[]);
    expect(again.map((f) => f.path)).toContain("label_check.csv");
    expect(again.find((f) => f.path === "label_check.csv")!.text).toContain("ng_2.png");
    expect(document.body.textContent).toContain("書き出しました");
  });

  it("removes a half-written export folder when writing fails", async () => {
    const engine = await startApp(async () => "/out");
    const withImages = [...document.querySelectorAll("label")].find((l) => l.textContent?.includes("画像も保存"))!;
    withImages.querySelector("input")!.click();
    engine.exportWrite.mockRejectedValueOnce("disk full");
    await click("フォルダを選んで書き出す");
    const folder = await engine.exportCreate.mock.results[0].value;
    expect(engine.exportDiscard).toHaveBeenCalledWith(folder);
    expect(document.body.textContent).toContain("書き出しに失敗しました: disk full 途中まで書き出したフォルダは削除しました。");
    const reveal = [...document.querySelectorAll("button")].find((b) => b.textContent === "Finder で表示")!;
    expect(reveal.hidden).toBe(true); // nothing finished to show

    // When something else is in it, the folder stays and the message says where.
    engine.exportDiscard.mockResolvedValueOnce(false);
    engine.exportWrite.mockRejectedValueOnce("disk full");
    await click("フォルダを選んで書き出す");
    // The folder name has the time in it: this export's own folder, not the first one's.
    const kept = await engine.exportCreate.mock.results.at(-1)!.value;
    expect(engine.exportDiscard).toHaveBeenLastCalledWith(kept);
    expect(document.body.textContent).toContain(`削除できませんでした (書き出し以外のファイルがあるため): ${kept}`);

    // No folder made: nothing to remove.
    engine.exportDiscard.mockClear();
    engine.exportCreate.mockRejectedValueOnce("no access");
    await click("フォルダを選んで書き出す");
    expect(engine.exportDiscard).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain("書き出しに失敗しました: no access");
  });

  it("keeps exclusions per dataset when switching", async () => {
    const engine = await startApp();
    await click("学習画像の点検");
    await click("この画像を学習から外す");
    const select = document.querySelector<HTMLSelectElement>('select[aria-label="データセット"]')!;
    select.value = OTHER.path;
    select.dispatchEvent(new Event("change"));
    await settle();
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", OTHER.path, { size: 64, preprocess: "none", exclude: [] });
    expect(document.querySelector(".exclusion-note")).toBeNull();
    const calls = engine.analyzeAll.mock.calls.length;
    const back = document.querySelector<HTMLSelectElement>('select[aria-label="データセット"]')!;
    back.value = DATASET.path;
    back.dispatchEvent(new Event("change"));
    await settle();
    // Back to the first dataset: its exclusion still applies, and that fit was kept.
    expect(engine.analyzeAll.mock.calls.length).toBe(calls);
    expect(document.querySelector(".exclusion-note")?.textContent).toContain("1 枚");
  });

  it("folds the export section away until it is opened, and remembers that", async () => {
    await startApp();
    const section = () => document.querySelector<HTMLDetailsElement>("details.export-section")!;
    expect(section().open).toBe(false);
    expect(section().querySelector(".hint")!.getAttribute("title")).toContain("training_check.csv");
    section().open = true;
    section().dispatchEvent(new Event("toggle"));
    await startApp();
    expect(section().open).toBe(true);
  });

  it("searches every resolution x preprocessing and switches to a setting found", async () => {
    const engine = await startApp();
    const before = engine.analyzeAll.mock.calls.length;
    await click("最適な設定を探す");
    // 4 resolutions x 2 preprocessings x 3 methods, the one already analysed reused.
    expect(engine.analyzeAll.mock.calls.length - before).toBe(23);
    const box = document.querySelector(".search-result")!;
    // Every setting scores the same here: the smallest, plainest one, already in use.
    expect(box.textContent).toContain("おすすめ: 64 px・なし・手法 padim_lite");
    expect(box.textContent).toContain("今の設定です");
    const rows = [...box.querySelectorAll<HTMLElement>("tbody tr")];
    expect(rows).toHaveLength(8);
    expect(rows.every((r) => r.classList.contains("tie-best"))).toBe(true);

    rows.find((r) => r.textContent?.startsWith("160 px・位置合わせ"))!.click();
    await settle();
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", DATASET.path, { size: 160, preprocess: "align", exclude: [] });
    expect(document.querySelector<HTMLSelectElement>('select[aria-label="前処理"]')!.value).toBe("align");
    // The outcome stays, now marking the setting in use.
    expect(document.querySelector(".search-result tr.selected")?.textContent).toContain("160 px・位置合わせ");
    // The comparison table shows the method analysed at the new setting.
    const compared = [...document.querySelectorAll(".compare-table:not(.search-table) tbody tr")].map((r) => r.textContent);
    expect(compared).toHaveLength(1);
    expect(compared[0]).toContain("手法 padim_lite");
  });

  it("can stop a search", async () => {
    const engine = await startApp();
    const before = engine.analyzeAll.mock.calls.length;
    void click("最適な設定を探す");
    await click("中止");
    expect(engine.analyzeAll.mock.calls.length - before).toBeLessThan(23);
    expect(document.querySelector(".search-result")).toBeNull();
    expect(document.body.textContent).toContain("最適な設定を探す");
  });
});
