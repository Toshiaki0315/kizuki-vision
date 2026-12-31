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
const { t } = await import("../lib/i18n");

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
  ...(id === "patchcore_cnn" ? {} : { tag: { ja: `特徴 ${id}`, en: `Trait ${id}` } }),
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

function button(text: string): HTMLButtonElement;
function button(text: string, required: false): HTMLButtonElement | null;
function button(text: string, required = true): HTMLButtonElement | null {
  const found = [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === text) ?? null;
  if (!found && required) throw new Error(`No button "${text}"`);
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

type FakeEngine = ReturnType<typeof fakeEngine>;

async function startApp(
  pickFolder: () => Promise<string | null> = async () => null,
  /** Changes the fake engine before the app starts. */
  tweak: (engine: FakeEngine) => void = () => {},
) {
  const engine = fakeEngine();
  tweak(engine);
  const host = document.createElement("div");
  document.body.replaceChildren(host);
  await new App(host, engine as unknown as Engine, pickFolder).start();
  await settle();
  return engine;
}

/** Pick `value` in the select labelled `label`. */
async function choose(label: string, value: string) {
  const select = document.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`)!;
  select.value = value;
  select.dispatchEvent(new Event("change"));
  await settle();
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

  it("says which method the CNN method narrows its regions with", async () => {
    await startApp(undefined, (engine) => {
      const plain = engine.analyzeAll.getMockImplementation()!;
      engine.analyzeAll.mockImplementation(async (method, dataset, opts) => {
        const r = await plain(method, dataset, opts);
        return { ...r, fit: { ...r.fit, refine: { method: "pca_patch", scores: { none: 0.12, pca_patch: 0.8, padim_lite: 0.5 } } } };
      });
    });
    expect(metrics()["位置の絞り込み"]).toBe("手法 pca_patch");
    const hint = [...document.querySelectorAll(".metrics dt")].find((dt) => dt.textContent === "位置の絞り込み")!.getAttribute("title")!;
    expect(hint).toContain("そのまま 0.12、手法 pca_patch 0.80、手法 padim_lite 0.50");
  });

  it("shows no narrowing row for the other methods, and says when nothing narrows better", async () => {
    await startApp();
    expect(metrics()["位置の絞り込み"]).toBeUndefined();
    document.body.innerHTML = "";
    await startApp(undefined, (engine) => {
      const plain = engine.analyzeAll.getMockImplementation()!;
      engine.analyzeAll.mockImplementation(async (method, dataset, opts) => {
        const r = await plain(method, dataset, opts);
        return { ...r, fit: { ...r.fit, refine: { method: null, scores: { none: 0.3, pca_patch: 0.2 } } } };
      });
    });
    expect(metrics()["位置の絞り込み"]).toBe("しない (絞っても良くならない)");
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
    // Six training images: the auto threshold covers their fitted bound, a little above the
    // highest (0.9); without ok_5.png the bound of 0.20..0.24 sets it.
    expect(metrics()["外したときの自動閾値"]).toBe("0.904 → 0.252");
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
    await choose("手法", "patchcore_cnn");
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
    const compared = [...document.querySelectorAll(".compare-table:not(.search-table) tbody tr:not(.pending)")].map((r) => r.textContent);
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

/** Analyses where `fast` methods (and the 96 px setting) infer faster, as accurately. */
function speeds(fast: string[]) {
  return (engine: FakeEngine) => {
    const plain = engine.analyzeAll.getMockImplementation()!;
    engine.analyzeAll.mockImplementation(async (method, dataset, opts) => {
      const r = await plain(method, dataset, opts);
      const ms = (fast.includes(method) ? 0.5 : 1) * (opts.size === 96 ? 0.2 : 1);
      return { ...r, images: r.images.map((im) => ({ ...im, inference_ms: ms })) };
    });
  };
}

const NOT_READY = {
  ready: false,
  problem: "missing_packages" as const,
  python: ".venv/bin/python",
  python_version: "3.12.0",
  min_python: "3.10",
  missing: ["torch"],
  detail: "",
  setup_command: "bash scripts/setup_python.sh",
};

describe("App around the analysis", () => {
  it("asks for the Python environment first, copies the command and re-checks", async () => {
    const writeText = vi.fn(async () => {});
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const engine = await startApp(undefined, (e) => e.environment.mockResolvedValue(NOT_READY));
    expect(document.body.textContent).toContain("必要なパッケージがインストールされていません: torch");
    expect(document.querySelector(".setup-command code")?.textContent).toBe("bash scripts/setup_python.sh");
    await click("コピー");
    expect(writeText).toHaveBeenCalledWith("bash scripts/setup_python.sh");
    expect(button("コピーしました")).toBeTruthy();

    await click("もう一度確認");
    expect(document.body.textContent).toContain("まだ準備ができていません");
    expect(engine.analyzeAll).not.toHaveBeenCalled();

    await click("English");
    expect(document.body.textContent).toContain("The Python environment needs to be set up");
    expect(document.documentElement.lang).toBe("en");

    engine.environment.mockResolvedValue({ ready: true } as never);
    await click("Check again");
    expect(engine.analyzeAll).toHaveBeenCalledTimes(1);
    expect(document.querySelector(".setup")).toBeNull();
  });

  it("offers the methods in a drop-down list: one is in use at a time", async () => {
    const engine = await startApp();
    const select = document.querySelector<HTMLSelectElement>('select[aria-label="手法"]')!;
    expect([...select.options].map((o) => [o.value, o.textContent])).toEqual(METHODS.map((id) => [id, `手法 ${id}`]));
    expect(select.value).toBe("padim_lite");
    expect(document.querySelector('input[type="radio"]')).toBeNull();

    await choose("手法", "pca_patch");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("pca_patch", DATASET.path, { size: 64, preprocess: "none", exclude: [] });
    expect(document.querySelector(".guide-card.selected .method-name")?.textContent).toBe("手法 pca_patch");
    expect(select.disabled).toBe(false);
  });

  it("shows the inspection, the comparison and the guide one at a time, in tabs", async () => {
    await startApp();
    const tabs = () => [...document.querySelectorAll<HTMLButtonElement>(".main-tab")];
    const shown = () => [...document.querySelectorAll<HTMLElement>(".tab-page")].filter((p) => !p.hidden).map((p) => p.dataset.tab);
    expect(tabs().map((b) => b.textContent)).toEqual(["検査・スコア分析", "手法比較", "手法ガイド"]);
    expect(shown()).toEqual(["inspect"]);
    expect(tabs().map((b) => b.getAttribute("aria-selected"))).toEqual(["true", "false", "false"]);

    tabs()[1].click();
    expect(shown()).toEqual(["compare"]);
    expect(tabs()[1].classList.contains("active")).toBe(true);
    expect(document.querySelector('.tab-page[data-tab="compare"] .compare-body')).not.toBeNull();

    tabs()[2].click();
    expect(shown()).toEqual(["guide"]);
    expect(document.querySelector('.tab-page[data-tab="guide"] .guide-card.selected .method-name')?.textContent).toBe("手法 padim_lite");

    // The tab survives the screen being rebuilt (here, by switching the language).
    await click("English");
    expect(shown()).toEqual(["guide"]);
    expect(tabs().map((b) => b.textContent)).toEqual(["Inspection & scores", "Method Comparison", "Method Guide"]);
  });

  it("always lists every method in the comparison and in the guide", async () => {
    const engine = await startApp();
    const rows = () => [...document.querySelectorAll<HTMLTableRowElement>(".compare-table:not(.search-table) tbody tr")];
    // Only the method in use has been analysed: the others are listed without figures.
    expect(rows().map((r) => r.cells[0].textContent)).toEqual(METHODS.map((id) => `手法 ${id}`));
    expect(rows().map((r) => r.classList.contains("pending"))).toEqual([false, true, true]);
    expect(rows()[1].textContent).toContain("未解析");
    expect(rows()[0].classList.contains("selected")).toBe(true);

    const cards = () => [...document.querySelectorAll<HTMLElement>(".guide-card")];
    // Grouped by family: the patch-feature methods, then the CNN ones.
    expect(cards().map((c) => c.querySelector(".method-name")?.textContent)).toEqual(["手法 padim_lite", "手法 pca_patch", "手法 patchcore_cnn"]);
    expect(cards().map((c) => c.classList.contains("selected"))).toEqual([true, false, false]);

    // A listed method that has no figures yet is analysed when its row is clicked.
    rows()[2].click();
    await settle();
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("pca_patch", DATASET.path, { size: 64, preprocess: "none", exclude: [] });
    expect(rows().filter((r) => r.classList.contains("pending")).map((r) => r.cells[0].textContent)).toEqual(["手法 patchcore_cnn"]);
    expect(cards().map((c) => c.classList.contains("selected"))).toEqual([false, true, false]);
  });

  it("lays the guide out by family, names the method in use on top and jumps to its card", async () => {
    await startApp();
    const guide = document.querySelector<HTMLElement>(".guide-body")!;
    expect([...guide.querySelectorAll(".guide-group > h3")].map((x) => x.textContent)).toEqual(["パッチ特徴系", "CNN 特徴系"]);
    expect(guide.querySelector(".guide-current")?.textContent).toContain("検査・スコア分析で選択中: 手法 padim_lite");
    const card = guide.querySelector<HTMLElement>(".guide-card.selected")!;
    expect(card.querySelector(".in-use")?.textContent).toBe("▶ 検査・スコア分析で選択中");
    expect([...card.querySelectorAll("h4")].map((x) => x.textContent)).toEqual(["【概要】", "【アルゴリズム】", "【長所】", "【短所】"]);
    expect(guide.querySelectorAll(".guide-card:not(.selected) .in-use")).toHaveLength(0);
    // A few words on what each method is good for, under its name; none for a method that has no tag.
    expect([...guide.querySelectorAll(".guide-card")].map((c) => c.querySelector(".method-tag")?.textContent ?? null)).toEqual([
      "特徴 padim_lite",
      "特徴 pca_patch",
      null,
    ]);

    const scrolled = vi.fn();
    card.scrollIntoView = scrolled;
    await click("この手法の解説へ移動");
    expect(scrolled).toHaveBeenCalled();
  });

  it("analyses the methods without figures when the comparison tab is opened, and again for another dataset", async () => {
    const engine = await startApp();
    const pending = () => document.querySelectorAll(".compare-table:not(.search-table) tbody tr.pending").length;
    const analysed = () => engine.analyzeAll.mock.calls.map((c) => `${c[0]}@${c[1]}`);
    expect(pending()).toBe(2);
    expect(analysed()).toEqual([`padim_lite@${DATASET.path}`]); // nothing more until the tab is opened

    document.querySelectorAll<HTMLButtonElement>(".main-tab")[1].click();
    await settle();
    expect(pending()).toBe(0);
    expect(analysed().sort()).toEqual(METHODS.map((id) => `${id}@${DATASET.path}`).sort());

    // Opening it again has nothing left to do.
    document.querySelectorAll<HTMLButtonElement>(".main-tab")[0].click();
    document.querySelectorAll<HTMLButtonElement>(".main-tab")[1].click();
    await settle();
    expect(analysed()).toHaveLength(METHODS.length);

    // With the tab open, another dataset is compared as soon as it is shown.
    await choose("データセット", OTHER.path);
    expect(pending()).toBe(0);
    expect(analysed().filter((c) => c.endsWith(`@${OTHER.path}`)).sort()).toEqual(METHODS.map((id) => `${id}@${OTHER.path}`).sort());
  });

  it("leaves the app's name to the window's title bar", async () => {
    await startApp();
    const header = document.querySelector(".app-header")!;
    expect(header.textContent).not.toContain("Kizuki-Vision");
    expect(header.querySelector("h1")?.textContent).toBe("外観検査・画像異常検知 PoC & 学習ツール");
  });

  it("switches the language and remembers it", async () => {
    await startApp();
    await click("English");
    expect(localStorage.getItem("kizuki.lang")).toBe("en");
    expect(button("日本語")).toBeTruthy();
    expect(document.querySelector(".guide-card.selected .method-name")?.textContent).toBe("Method padim_lite");
    await startApp();
    expect(document.querySelector(".guide-card.selected .method-name")?.textContent).toBe("Method padim_lite");
  });

  it("shows the engine's error when starting or analysing fails", async () => {
    await startApp(undefined, (e) => e.projectRoot.mockRejectedValue("no engine"));
    expect(document.querySelector(".error")?.textContent).toBe("エンジンのエラー: no engine");

    await startApp(undefined, (e) => e.analyzeAll.mockRejectedValue("fit failed"));
    const error = document.querySelector<HTMLElement>(".error")!;
    expect(error.hidden).toBe(false);
    expect(error.textContent).toBe("エンジンのエラー: fit failed");
  });

  it("says so when a dataset has no test images, and still checks the training images", async () => {
    const empty: DatasetInfo = { ...DATASET, test: [] };
    await startApp(undefined, (e) => {
      e.listDatasets.mockResolvedValue([empty]);
      e.analyzeAll.mockImplementation(async (method: string, _d: string, opts: AnalysisOptions) => ({
        fit: fitFor(method, opts),
        images: [],
        aspect: 1,
        pixel_auroc: null,
      }));
    });
    expect(document.querySelector<HTMLElement>(".error")!.hidden).toBe(true);
    expect(document.querySelector(".image-list")?.textContent).toBe("評価画像がありません。test/ フォルダに画像を入れてください。");
    expect(metrics()["判定"]).toBeUndefined();

    await click("ラベルの点検");
    expect(document.querySelector<HTMLElement>(".error")!.hidden).toBe(true);
    await click("学習画像の点検");
    expect(rows().length).toBe(TRAIN.length);
    await click("評価画像");
    expect(document.querySelector<HTMLElement>(".error")!.hidden).toBe(true);
    expect(rows()).toEqual([]);
  });

  it("reads the dataset again and re-analyses it when asked to reload", async () => {
    const engine = await startApp();
    await click(`残り ${METHODS.length - 1} 手法を解析`);
    expect(engine.analyzeAll).toHaveBeenCalledTimes(METHODS.length);
    expect(document.querySelector(".side")?.textContent).toContain(`正常学習画像: ${TRAIN.length} 枚`);

    // Two more training images were put into the folder.
    engine.openFolder.mockResolvedValue([{ ...DATASET, train_count: TRAIN.length + 2 }]);
    await click("再読み込み");
    expect(engine.openFolder).toHaveBeenCalledWith(DATASET.path);
    expect(engine.analyzeAll).toHaveBeenCalledTimes(METHODS.length + 1); // the shown method, afresh
    expect(document.querySelector(".side")?.textContent).toContain(`正常学習画像: ${TRAIN.length + 2} 枚`);
    expect(button(`残り ${METHODS.length - 1} 手法を解析`, false)).not.toBeNull(); // the other methods' results are gone

    engine.openFolder.mockRejectedValue("Folder not found");
    await click("再読み込み");
    expect(document.querySelector(".notice")?.textContent).toContain("Folder not found");
    expect(engine.analyzeAll).toHaveBeenCalledTimes(METHODS.length + 1);
  });

  it("opens a folder, analyses it and takes it off the list again", async () => {
    const added: DatasetInfo = { ...DATASET, name: "追加", path: "/q/追加" };
    const engine = await startApp(async () => "/q", (e) => e.openFolder.mockResolvedValue([added]));
    expect(button("一覧から外す", false)).toBeNull(); // a bundled sample cannot be removed
    await click("フォルダを開く…");
    expect(engine.openFolder).toHaveBeenCalledWith("/q");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", added.path, { size: 64, preprocess: "none", exclude: [] });
    expect(document.querySelector('optgroup[label="追加したフォルダ"] option')?.textContent).toBe("追加");
    expect(JSON.parse(localStorage.getItem("kizuki.folders")!)).toEqual(["/q"]);

    await click("一覧から外す");
    expect(document.querySelector('optgroup[label="追加したフォルダ"]')).toBeNull();
    expect(document.querySelector<HTMLSelectElement>('select[aria-label="データセット"]')!.value).toBe(DATASET.path);
  });

  it("says which folder could not be opened", async () => {
    localStorage.setItem("kizuki.folders", JSON.stringify(["/gone"]));
    const engine = await startApp(async () => "/bad", (e) => e.openFolder.mockRejectedValue("not a dataset"));
    expect(document.querySelector(".notice")?.textContent).toBe("フォルダを開けませんでした: /gone (not a dataset)");
    await click("フォルダを開く…");
    expect(document.querySelector(".notice")?.textContent).toBe("フォルダを開けませんでした: /bad (not a dataset)");
    // Cancelling the picker changes nothing.
    engine.openFolder.mockClear();
    await startApp(async () => null);
    await click("フォルダを開く…");
    expect(engine.openFolder).not.toHaveBeenCalled();
  });

  it("re-analyses at another resolution or preprocessing, keeping the min area's real size", async () => {
    const engine = await startApp();
    await choose("解析解像度 (長辺)", "128");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", DATASET.path, { size: 128, preprocess: "none", exclude: [] });
    expect(localStorage.getItem("kizuki.resolution")).toBe("128");
    expect(document.body.textContent).toContain("80 px"); // 20 px at 64 is 80 px at 128
    await choose("前処理", "align");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", DATASET.path, { size: 128, preprocess: "align", exclude: [] });
    const calls = engine.analyzeAll.mock.calls.length;
    await choose("前処理", "align"); // the same again: nothing to do
    expect(engine.analyzeAll.mock.calls.length).toBe(calls);
  });

  it("re-judges with the min area slider, the score chart and the ground-truth switch", async () => {
    await startApp();
    const area = document.querySelector<HTMLInputElement>('input[type="range"]:not([max="1"])')!;
    area.value = "40"; // larger than the 36 px spots
    area.dispatchEvent(new Event("input"));
    area.dispatchEvent(new Event("change"));
    await settle();
    expect(document.body.textContent).toContain("40 px");

    const chart = document.querySelector<HTMLCanvasElement>("canvas.histogram")!;
    chart.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 100 }) as DOMRect;
    let captured = false;
    chart.setPointerCapture = () => void (captured = true);
    chart.hasPointerCapture = () => captured;
    chart.dispatchEvent(Object.assign(new MouseEvent("pointerdown", { clientX: 100 }), { pointerId: 1 }));
    chart.dispatchEvent(Object.assign(new MouseEvent("pointermove", { clientX: 120 }), { pointerId: 1 }));
    await settle();
    expect(button("自動閾値に戻す").hidden).toBe(false);

    const gt = [...document.querySelectorAll("label.check")].find((l) => l.textContent?.includes("正解"))!.querySelector("input")!;
    gt.click();
    await settle();
    expect(gt.checked).toBe(false);
  });

  it("shows where the export went in Finder, and when that fails", async () => {
    const engine = await startApp(async () => "/out");
    [...document.querySelectorAll("label")].find((l) => l.textContent?.includes("画像も保存"))!.querySelector("input")!.click();
    await click("フォルダを選んで書き出す");
    const folder = await engine.exportCreate.mock.results[0].value;
    await click("Finder で表示");
    expect(engine.exportReveal).toHaveBeenCalledWith(folder);
    engine.exportReveal.mockRejectedValueOnce("gone");
    await click("Finder で表示");
    expect(document.querySelector(".export-status")?.textContent).toBe("Finder で表示できませんでした: gone");
  });

  it("exports the images too", async () => {
    const engine = await startApp(async () => "/out");
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue("data:image/png;base64,AAAA");
    await click("フォルダを選んで書き出す");
    const files = engine.exportWrite.mock.calls.flatMap((c) => c[1] as { path: string; base64?: string }[]);
    const pngs = files.filter((f) => f.path.endsWith(".png"));
    expect(pngs).toHaveLength(TEST.length);
    expect(pngs.every((f) => f.base64 === "AAAA")).toBe(true);
  });

  it("names the methods that failed to analyse", async () => {
    await startApp(undefined, (e) => {
      const plain = e.analyzeAll.getMockImplementation()!;
      e.analyzeAll.mockImplementation(async (method, dataset, opts) => {
        if (method === "pca_patch") throw "out of memory";
        return plain(method, dataset, opts);
      });
    });
    await click("残り 2 手法を解析");
    expect(document.querySelector(".compare-controls .error-text")?.textContent).toBe("失敗: 手法 pca_patch (out of memory)");
  });

  it("recommends a method as accurate but clearly faster, and switches to it", async () => {
    const engine = await startApp(undefined, speeds(["pca_patch"]));
    await click("残り 2 手法を解析");
    const rec = document.querySelector(".recommend")!;
    expect(rec.textContent).toContain("おすすめ: 手法 pca_patch");
    expect(rec.textContent).toContain("2.0 倍速い");
    await click("この手法にする");
    expect(document.querySelector<HTMLSelectElement>('select[aria-label="手法"]')!.value).toBe("pca_patch");
    expect(engine.analyzeAll.mock.calls.filter((c) => c[0] === "pca_patch")).toHaveLength(1); // reused from the comparison
  });

  it("keeps the most accurate method and setting when the faster ones gain too little", async () => {
    const engine = await startApp(undefined, (e) => {
      const plain = e.analyzeAll.getMockImplementation()!;
      e.analyzeAll.mockImplementation(async (method, dataset, opts) => {
        const r = await plain(method, dataset, opts);
        // 1.25x faster: below the 1.5x worth giving up the most accurate one for.
        const ms = (method === "pca_patch" ? 0.8 : 1) * (opts.size === 96 ? 0.8 : 1);
        return { ...r, images: r.images.map((im) => ({ ...im, inference_ms: ms })) };
      });
    });
    await click("残り 2 手法を解析");
    const rec = document.querySelector(".recommend")!;
    expect(rec.textContent).toContain("おすすめ: 手法 padim_lite");
    expect(rec.textContent).toContain(t("ja", "recommendTiedAccurate", { others: "手法 patchcore_cnn、手法 pca_patch" }));
    await click("最適な設定を探す");
    expect(document.querySelector(".search-result")!.textContent).toContain(t("ja", "searchTiedAccurate", { n: 7 }));
    expect(engine.analyzeAll).toHaveBeenCalled();
  });

  it("recommends a faster setting found by the search, notes failures and later changes", async () => {
    const engine = await startApp(undefined, (e) => {
      speeds([])(e);
      const timed = e.analyzeAll.getMockImplementation()!;
      e.analyzeAll.mockImplementation(async (method, dataset, opts) => {
        if (method === "pca_patch" && opts.size === 128) throw "too big";
        return timed(method, dataset, opts);
      });
    });
    await click("最適な設定を探す");
    const box = () => document.querySelector(".search-result")!;
    expect(box().textContent).toContain("おすすめ: 96 px・なし");
    expect(box().textContent).toContain("解析できなかった組み合わせ: 128 px・なし・手法 pca_patch、128 px・位置合わせ (向き・位置をそろえる)・手法 pca_patch");
    await choose("許容誤検出率", "0");
    expect(box().textContent).toContain("探したあとで最小欠陥面積か許容誤検出率を変えました");
    await click("この設定にする");
    expect(engine.analyzeAll).toHaveBeenLastCalledWith("padim_lite", DATASET.path, { size: 96, preprocess: "none", exclude: [] });
    expect(box().textContent).toContain("今の設定です");
  });

  it("says when the exact what-if fit fails, and lets it be tried again", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const engine = await startApp(undefined, (e) => e.fit.mockRejectedValueOnce("busy"));
    await click("学習画像の点検");
    await click("計算する");
    expect(metrics()["外したときの自動閾値"]).toContain("計算できませんでした。");
    expect(error).toHaveBeenCalledWith("busy");
    await click("計算する");
    expect(engine.fit).toHaveBeenCalledTimes(2);
    expect(metrics()["外したときの自動閾値"]).toBe("0.904 → 0.252");
  });

  it("shows the error when the training images cannot be fetched", async () => {
    const engine = await startApp(undefined, (e) => e.trainImages.mockRejectedValue("read error"));
    await click("学習画像の点検");
    expect(document.querySelector(".error")?.textContent).toBe("エンジンのエラー: read error");
    expect(rows()).toEqual([]);
    expect(document.querySelector(".image-list")?.textContent).toBe("学習画像を読み込めませんでした。");
    // No retrying on every redraw: once, until the tab is opened again.
    expect(engine.trainImages).toHaveBeenCalledTimes(1);
    engine.trainImages.mockResolvedValue(TRAIN.map((image) => ({ image, input_png: "" })));
    await click("評価画像");
    await click("学習画像の点検");
    expect(engine.trainImages).toHaveBeenCalledTimes(2);
    expect(rows()[0]).toBe("ok_5.png | 0.900 | 要確認");
  });

  it("moves through the rows of both checks", async () => {
    await startApp();
    await click("学習画像の点検");
    const item = (name: string) =>
      [...document.querySelectorAll<HTMLButtonElement>(".image-list .image-item")].find((b) => b.textContent?.includes(name))!;
    item("ok_2.png").click();
    await settle();
    expect(document.querySelector(".image-item.selected")?.textContent).toContain("ok_2.png");
    expect(metrics()["自動閾値を決めている"]).toBe("いいえ");

    await click("全手法");
    await click("全手法で比較する");
    item("ok_3.png").click();
    await settle();
    expect(document.querySelector(".image-item.selected")?.textContent).toContain("ok_3.png");

    await click("ラベルの点検");
    item("ok_1.png").click();
    await settle();
    expect(document.querySelector(".image-item.selected")?.textContent).toContain("ok_1.png");
    expect(metrics()["判定"]).toBe("OK");

    await click("評価画像");
    item("ng_1.png").click();
    await settle();
    expect(document.querySelector(".image-item.selected")?.textContent).toContain("ng_1.png");
  });
});

describe("races and redraws", () => {
  const datasetShown = () => document.querySelector<HTMLSelectElement>('select[aria-label="データセット"]')!.value;
  const compareRow = (id: string) =>
    [...document.querySelectorAll<HTMLElement>(".compare-table tbody tr")].find((r) => r.textContent!.includes(id))!;
  const analyses = (engine: FakeEngine, id: string) => engine.analyzeAll.mock.calls.filter((c) => c[0] === id).length;
  /** patchcore_cnn fails; the others work. */
  const oneFails = (e: FakeEngine) => {
    const plain = e.analyzeAll.getMockImplementation()!;
    e.analyzeAll.mockImplementation(async (m, d, o) => {
      if (m === "patchcore_cnn") throw new Error("boom");
      return plain(m, d, o);
    });
  };

  it("stays on the dataset picked while another one is being read again, whose results are dropped", async () => {
    let release: (v: DatasetInfo[]) => void = () => {};
    const engine = await startApp(undefined, (e) => {
      e.openFolder.mockImplementation(() => new Promise((r) => (release = r)));
    });
    await click("再読み込み");
    await choose("データセット", OTHER.path);
    release([DATASET]);
    await settle();
    expect(datasetShown()).toBe(OTHER.path);
    const before = engine.analyzeAll.mock.calls.length;
    await choose("データセット", DATASET.path);
    expect(engine.analyzeAll.mock.calls.length).toBe(before + 1);
  });

  it("asks for the training images again when the dataset is read again while they load", async () => {
    let first: (v: { image: string; input_png: string }[]) => void = () => {};
    const engine = await startApp(undefined, (e) => {
      e.trainImages.mockImplementationOnce(() => new Promise((r) => (first = r)));
    });
    await click("学習画像の点検");
    await click("再読み込み");
    first(TRAIN.slice(1).map((image) => ({ image, input_png: "" }))); // the files as they were
    await settle();
    expect(engine.trainImages).toHaveBeenCalledTimes(2);
    expect(rows()).toHaveLength(TRAIN.length);
  });

  it("drops a what-if fit that was running when the dataset was read again", async () => {
    let finish: () => void = () => {};
    await startApp(undefined, (e) => {
      const plain = e.fit.getMockImplementation()!;
      e.fit.mockImplementationOnce((m, d, o) => new Promise((r) => (finish = () => r(plain(m, d, o)))));
    });
    await click("学習画像の点検");
    await click("計算する");
    expect(metrics()["外したときの自動閾値"]).toBe("計算中…");
    await click("再読み込み");
    finish();
    await settle();
    expect(metrics()["外したときの自動閾値"]).toBe("計算する");
  });

  it("shows and exports nothing of the previous method when the one switched to fails", async () => {
    await startApp(async () => "/out", oneFails);
    expect(rows().length).toBeGreaterThan(0);
    await choose("手法", "patchcore_cnn");
    expect(document.querySelector(".error")?.textContent).toContain("boom");
    expect(rows()).toEqual([]);
    expect(button("フォルダを選んで書き出す").disabled).toBe(true);
    await choose("手法", "padim_lite");
    expect(rows().length).toBeGreaterThan(0);
    expect(button("フォルダを選んで書き出す").disabled).toBe(false);
  });

  it("exports under the method and settings shown when the export began", async () => {
    let pick: (v: string) => void = () => {};
    const engine = await startApp(() => new Promise<string>((r) => (pick = r)));
    [...document.querySelectorAll("label")].find((l) => l.textContent?.includes("画像も保存"))!.querySelector("input")!.click();
    await click("フォルダを選んで書き出す");
    await choose("手法", "pca_patch");
    await choose("解析解像度 (長辺)", "128");
    pick("/out");
    await settle();
    expect(engine.exportCreate).toHaveBeenCalledWith("/out", expect.stringContaining("padim_lite"));
    const files = engine.exportWrite.mock.calls.flatMap((c) => c[1] as { path: string; text?: string }[]);
    const settings = files.find((f) => f.path === "settings.csv")!.text!;
    expect(settings).toContain("手法 ID,padim_lite");
    expect(settings).toContain("解析解像度 (長辺 px),64");
  });

  it("looks at the files again when a listed folder is opened again", async () => {
    const engine = await startApp(async () => DATASET.path);
    const before = analyses(engine, "padim_lite");
    engine.openFolder.mockResolvedValue([{ ...DATASET, train_count: TRAIN.length + 2 }]);
    await click("フォルダを開く…");
    expect(analyses(engine, "padim_lite")).toBe(before + 1);
    expect(document.querySelector(".side")?.textContent).toContain(`正常学習画像: ${TRAIN.length + 2} 枚`);
  });

  it("looks at the files again when a folder is taken off the list and opened again", async () => {
    const added: DatasetInfo = { ...DATASET, name: "追加", path: "/q/追加" };
    const engine = await startApp(async () => "/q", (e) => e.openFolder.mockResolvedValue([added]));
    const ofAdded = () => engine.analyzeAll.mock.calls.filter((c) => c[1] === added.path).length;
    await click("フォルダを開く…");
    await click("一覧から外す");
    await click("フォルダを開く…");
    expect(ofAdded()).toBe(2);
  });

  it("names the masks that belong to no test image", async () => {
    await startApp(undefined, (e) => e.listDatasets.mockResolvedValue([{ ...DATASET, unmatched_masks: ["ng_8.png", "ng_9.png"] }]));
    const note = [...document.querySelectorAll(".side .notice")].map((n) => n.textContent).join();
    expect(note).toContain("2 枚");
    expect(note).toContain("ng_8.png");
  });

  it("shows the normal image the most anomalous place was compared with", async () => {
    await startApp(undefined, (e) => {
      const plain = e.analyzeAll.getMockImplementation()!;
      e.analyzeAll.mockImplementation(async (m, d, o) => {
        const r = await plain(m, d, o);
        if (m === "padim_lite") return { ...r, compares: "position", mean_png: "m" };
        if (m === "pca_patch") return { ...r, compares: "color", mean_png: null };
        const images = r.images.map((im, i) => ({ ...im, nearest: i === 0 ? { image: "ok_3.png", box: [1, 2, 3, 3], at: [4, 4, 3, 3] } : null }));
        return { ...r, images, compares: "nearest", normal_png: { "ok_3.png": "x" } } as AnalysisResult;
      });
    });
    const shown = () => document.querySelector<HTMLElement>(".compared")!;
    expect(shown().textContent).toContain(`正常画像 ${TRAIN.length} 枚すべてから作った基準`);
    expect([...shown().querySelectorAll("figcaption")].map((c) => c.textContent)).toEqual([`正常画像 ${TRAIN.length} 枚の平均 (参考)`]);
    await choose("手法", "pca_patch");
    expect(shown().textContent).toContain(`正常画像 ${TRAIN.length} 枚の色`);
    expect(shown().querySelectorAll("canvas")).toHaveLength(0);

    await choose("手法", "patchcore_cnn");
    expect([...shown().querySelectorAll("figcaption")].map((c) => c.textContent)).toEqual(["この画像で異常度が最も高い場所", "ok_3.png"]);
    document.querySelectorAll<HTMLElement>(".image-list .image-item")[3].click();
    await settle();
    expect(shown().textContent).toContain("違う場所が見つからなかった");

    // A training image is not judged against itself: nothing to show there.
    await click("学習画像の点検");
    expect(shown().hidden).toBe(true);
    await click("この画像を学習から外す");
    await click("評価画像");
    expect(shown().hidden).toBe(false);
    expect(shown().textContent).toContain("学習から外した 1 枚は使っていません");
  });

  it("keeps the normal image on the page while the threshold moves, so the page does not jump", async () => {
    await startApp(undefined, (e) => {
      const plain = e.analyzeAll.getMockImplementation()!;
      e.analyzeAll.mockImplementation(async (m, d, o) => ({ ...(await plain(m, d, o)), compares: "position", mean_png: "m" }));
    });
    const compared = document.querySelector<HTMLElement>(".compared")!;
    // Reading the chart's size lays the page out: anything hidden by then makes it shorter for a moment.
    const hidden: boolean[] = [];
    Object.defineProperty(document.querySelector("canvas.histogram")!, "clientWidth", {
      get: () => (hidden.push(compared.hidden), 400),
    });
    const slider = document.querySelector<HTMLInputElement>("input[type=range]")!;
    slider.value = "0.7";
    slider.dispatchEvent(new Event("input"));
    await settle();
    expect(hidden.length).toBeGreaterThan(0);
    expect(hidden).not.toContain(true);
  });

  it("leaves the normal image out when the engine does not tell", async () => {
    await startApp();
    expect(document.querySelector<HTMLElement>(".compared")!.hidden).toBe(true);
  });

  it("does not try a failed method again on its own, but does when asked", async () => {
    const engine = await startApp(undefined, oneFails);
    await click("手法比較");
    expect(analyses(engine, "patchcore_cnn")).toBe(1);
    compareRow("pca_patch").click();
    await settle();
    expect(analyses(engine, "patchcore_cnn")).toBe(1);
    // Still told why after a look at another dataset.
    await choose("データセット", OTHER.path);
    await choose("データセット", DATASET.path);
    expect(analyses(engine, "patchcore_cnn")).toBe(2); // once per dataset
    expect(document.querySelector(".compare-controls .error-text")?.textContent).toContain("手法 patchcore_cnn");
    await click("残り 1 手法を解析");
    expect(analyses(engine, "patchcore_cnn")).toBe(3);
    await click("再読み込み");
    expect(analyses(engine, "patchcore_cnn")).toBe(4);
  });

  it("draws the score chart at its visible width after a method change in another tab", async () => {
    const own = Object.getOwnPropertyDescriptor(Element.prototype, "clientWidth")!;
    Object.defineProperty(Element.prototype, "clientWidth", {
      configurable: true,
      get(this: Element) {
        return this.closest("[hidden]") ? 0 : 800;
      },
    });
    try {
      await startApp();
      const width = () => document.querySelector<HTMLCanvasElement>("canvas.histogram")!.width;
      expect(width()).toBe(800);
      await click("手法比較");
      compareRow("pca_patch").click();
      await settle();
      await click("検査・スコア分析");
      expect(width()).toBe(800);
    } finally {
      Object.defineProperty(Element.prototype, "clientWidth", own);
    }
  });
});
