/** Kizuki-Vision main window: dataset/method picker, 3-view inspection, sliders, method guide. */
import {
  compareRow,
  CompareRowCache,
  indistinguishableFromBest,
  sortRows,
  type CompareRow,
  type SortDir,
  type SortKey,
} from "../lib/compare";
import { DatasetCatalog } from "../lib/datasets";
import { PREPROCESSING, type AnalysisOptions, type ExportFile, type FitResult, type TrainImage, type DatasetInfo, type Engine, type MethodInfo, type Preprocess } from "../lib/engine";
import { ALLOWED_FPRS, readAllowedFpr, writeAllowedFpr } from "../lib/fpr";
import {
  labelConsensus,
  trainingConsensus,
  trustedMethods,
  typicalNormal,
  type LabelVotes,
  type TrainingVotes,
} from "../lib/consensus";
import { readExclusions, toggled, writeExclusions } from "../lib/exclusions";
import { inspectTraining, upperFence, type TrainingRow } from "../lib/inspection";
import { isCorrect, outcome, OUTCOME_KEYS } from "../lib/outcome";
import { preprocessLabelKey, readPreprocess, writePreprocess } from "../lib/preprocess";
import { localize, t, type Lang, type MessageKey } from "../lib/i18n";
import { maxMinArea, readResolution, RESOLUTIONS, scaleMinArea, writeResolution } from "../lib/resolution";
import { ResultStore } from "../lib/results";
import { describeSetup, type EnvStatus } from "../lib/setup";
import { Session, SessionCache } from "../lib/session";
import { ciRange, fmt, h, pct } from "./dom";
import { recommend } from "../lib/recommend";
import { recommendSetting, bestPerSetting, runPool, sameSetting, searchGrid, type Setting, type SettingPick, type SettingRows } from "../lib/search";
import { decodePng, drawDetected, drawHeatmap, drawHistogram, drawInput, exportImagePng, HIST_PAD, VIEW_SIZE } from "./draw";
import {
  comparisonTable,
  exportFolderName,
  imageFileName,
  imageTable,
  labelCheckTable,
  settingsTable,
  toCsv,
  trainingCheckTable,
} from "../lib/exporter";
import { thresholdFromX } from "../lib/histogram";

/** localStorage key: whether the export section is unfolded. */
const EXPORT_OPEN_KEY = "kizuki.exportOpen";
const DEFAULT_MIN_AREA = 20;
const PREFERRED_METHOD = "padim_lite";
const PREFERRED_DATASET = "基板配線";
/** Exported images sent to the backend per request. */
const EXPORT_BATCH = 8;

interface Refs {
  threshold: HTMLInputElement;
  thresholdValue: HTMLElement;
  minArea: HTMLInputElement;
  minAreaValue: HTMLElement;
  autoValue: HTMLElement;
  autoButton: HTMLButtonElement;
  metrics: HTMLElement;
  summary: HTMLElement;
  images: HTMLElement;
  listTabs: HTMLElement;
  histogramHint: HTMLElement;
  listLegend: HTMLElement;
  listHead: HTMLElement;
  guide: HTMLElement;
  datasetInfo: HTMLElement;
  methods: HTMLElement;
  compare: HTMLElement;
  views: { input: HTMLCanvasElement; heatmap: HTMLCanvasElement; detected: HTMLCanvasElement };
  viewTitle: HTMLElement;
  histogram: HTMLCanvasElement;
  histogramLegend: HTMLElement;
  overlay: HTMLElement;
  error: HTMLElement;
  exportButton: HTMLButtonElement;
  exportStatus: HTMLElement;
  revealButton: HTMLButtonElement;
}

/** What the left list shows: the test images, the training-image check or the label check. */
type ListMode = "test" | "train" | "labels";

export class App {
  private lang: Lang;
  private root = "";
  private readonly catalog: DatasetCatalog;
  private notices: string[] = [];
  private methods: MethodInfo[] = [];
  private datasetPath = "";
  private methodId = "";
  private imageIdx = 0;
  /** The left list shows the test images or the training images (to check the normal set). */
  private listMode: ListMode = "test";
  /** The training check ranks by the current method or by all analysed (trusted) methods. */
  private trainScope: "method" | "all" = "method";
  /** Selected row of the label check (a test image index); null selects the most doubtful. */
  private labelSel: number | null = null;
  private readonly sessionCache = new SessionCache();
  /** Selected training image by name; null selects the highest-scoring one. */
  private trainSel: string | null = null;
  /** Training images of the current dataset and options, fetched when the check is opened. */
  private trainImages: { key: string; images: TrainImage[] } | null = null;
  private trainLoading: string | null = null;
  /** Exact what-if fits: the current fit with one more training image left out. */
  private whatIf = new Map<string, FitResult | "pending" | "error">();
  private session: Session | null = null;
  private minArea = DEFAULT_MIN_AREA;
  /** Long side of the analysis image in pixels. */
  private size = readResolution(localStorage);
  private allowedFpr = readAllowedFpr(localStorage);
  private showGt = true;
  private loading: string | null = null;
  private error: string | null = null;
  private token = 0;
  private refs!: Refs;
  private readonly store: ResultStore;
  private compareProgress: string | null = null;
  private compareErrors: string[] = [];
  private compareToken = 0;
  /** The settings search: its progress while it runs, its outcome after. */
  private searchProgress: string | null = null;
  private searchToken = 0;
  private search: {
    dataset: string;
    exclude: string;
    /** Conditions the rows were judged under (min area at `size`). */
    minArea: number;
    size: number;
    allowedFpr: number;
    results: SettingRows[];
    errors: string[];
  } | null = null;
  /** Set while the Python environment is not ready: the setup screen is shown instead. */
  private setup: { status: EnvStatus; checking: boolean; retried: boolean } | null = null;
  /** Analyses the backend runs at once (engine processes). */
  private workers = 1;
  private compareSort: { key: SortKey; dir: SortDir } = { key: "imageAuroc", dir: "desc" };
  private readonly rowCache = new CompareRowCache();

  private exportImages = true;
  private exporting = false;
  /** Last export message and whether it is an error. */
  private exportMessage: { text: string; error: boolean } | null = null;
  /** Folder of the last finished export, for "Show in Finder". */
  private exportFolder: string | null = null;

  constructor(
    private readonly host: HTMLElement,
    private readonly engine: Engine,
    /** Shows a folder picker; resolves to the chosen folder or null. */
    private readonly pickFolder: () => Promise<string | null> = async () => null,
  ) {
    this.lang = localStorage.getItem("kizuki.lang") === "en" ? "en" : "ja";
    this.store = new ResultStore(engine);
    this.minArea = scaleMinArea(DEFAULT_MIN_AREA, RESOLUTIONS[0], this.size);
    this.catalog = new DatasetCatalog(engine, localStorage);
  }

  private t(key: MessageKey, vars?: Record<string, string | number>) {
    return t(this.lang, key, vars);
  }

  async start(): Promise<void> {
    const status = await this.engine.environment();
    if (!status.ready) {
      this.setup = { status, checking: false, retried: false };
      this.renderSetup();
      return;
    }
    this.setup = null;
    this.renderShell();
    try {
      this.root = await this.engine.projectRoot();
      const samples = `${this.root}/samples`;
      const [methods, failed, workers] = await Promise.all([
        this.engine.listMethods(),
        this.catalog.load(samples),
        this.engine.workers(),
      ]);
      this.workers = workers;
      this.methods = methods;
      this.notices = failed.map((f) => this.t("folderOpenFailed", { path: f.path, error: f.error }));
      this.methodId = (this.methods.find((m) => m.id === PREFERRED_METHOD) ?? this.methods[0]).id;
      const preferred = this.datasets.find((d) => d.name === PREFERRED_DATASET) ?? this.datasets[0];
      this.datasetPath = preferred?.path ?? "";
      this.renderShell();
      if (preferred) await this.analyze();
    } catch (e) {
      this.setError(e);
    }
  }

  // --- actions -----------------------------------------------------------

  private async analyze(): Promise<void> {
    if (!this.dataset) return;
    const token = ++this.token;
    const method = this.methods.find((m) => m.id === this.methodId)!;
    this.loading = this.t("loadingFit", { method: localize(method.name, this.lang) });
    this.error = null;
    this.refreshStatus();
    try {
      const result = await this.store.analyze(this.methodId, this.dataset.path, this.options);
      if (token !== this.token) return;
      this.session = new Session(result, this.minArea, this.allowedFpr);
      this.imageIdx = Math.min(this.imageIdx, result.images.length - 1);
      this.loading = null;
      this.renderDatasetInfo();
      this.syncSliders();
      this.update();
      // The method just analysed joins the comparison table.
      this.renderCompare();
    } catch (e) {
      if (token === this.token) this.setError(e);
    }
  }

  private setError(e: unknown) {
    this.loading = null;
    this.error = this.t("engineError", { message: String(e) });
    this.refreshStatus();
  }

  private async compareAll(): Promise<void> {
    if (!this.dataset) return;
    const token = ++this.compareToken;
    const dataset = this.dataset.path;
    const opts = this.options;
    const missing = this.methods.map((m) => m.id).filter((id) => !this.store.get(id, dataset, opts));
    const name = (id: string) => localize(this.methods.find((m) => m.id === id)!.name, this.lang);
    this.compareErrors = [];
    const out = await this.store.analyzeMany(
      missing,
      dataset,
      opts,
      (done, total, running) => {
        if (token !== this.compareToken) return;
        this.compareProgress = running.length
          ? this.t("compareProgress", { done, total, method: running.map(name).join(this.t("listSeparator")) })
          : null;
        this.renderCompare();
      },
      () => token !== this.compareToken,
      this.workers,
    );
    if (token !== this.compareToken) return;
    this.compareProgress = null;
    this.compareErrors = out.errors.map((e) => `${name(e.method)} (${e.error})`);
    this.renderCompare();
    if (this.listMode !== "test") this.update();
  }

  /**
   * Every method under every resolution x preprocessing, judged with the current
   * min area (scaled to each resolution) and allowed false-positive rate. Only the
   * comparison rows are kept: whole results at every setting would not fit in memory.
   */
  private async searchSettings(): Promise<void> {
    if (!this.dataset || this.searchProgress) return;
    const token = ++this.searchToken;
    const dataset = this.dataset.path;
    const exclude = this.exclusions;
    const [fromSize, minArea, allowedFpr] = [this.size, this.minArea, this.allowedFpr];
    const grid = searchGrid();
    const methods = this.methods.map((m) => m.id);
    const tasks = grid.flatMap((setting) => methods.map((method) => ({ setting, method })));
    const settingName = (st: Setting) => this.settingLabel(st);
    this.searchProgress = this.t("searchProgress", { done: 0, total: tasks.length });
    this.renderCompare();
    const out = await runPool(
      tasks,
      this.workers,
      async ({ setting, method }) => {
        const opts = { size: setting.size, preprocess: setting.preprocess, exclude };
        const result = this.store.get(method, dataset, opts) ?? (await this.engine.analyzeAll(method, dataset, opts));
        return compareRow(result, scaleMinArea(minArea, fromSize, setting.size), allowedFpr);
      },
      (done, total) => {
        if (token !== this.searchToken) return;
        this.searchProgress = this.t("searchProgress", { done, total });
        this.renderCompare();
      },
      () => token !== this.searchToken,
    );
    if (token !== this.searchToken) return;
    this.searchProgress = null;
    this.search = {
      dataset,
      exclude: exclude.join("\u0001"),
      minArea,
      size: fromSize,
      allowedFpr,
      results: grid.map((setting) => ({
        setting,
        rows: tasks.flatMap((t, i) => (sameSetting(t.setting, setting) && out.results[i] ? [out.results[i]!] : [])),
      })),
      errors: out.errors.map((e) => `${settingName(e.task.setting)}・${this.methodName(e.task.method)}`),
    };
    this.renderCompare();
  }

  private cancelSearch() {
    this.searchToken++;
    this.searchProgress = null;
  }

  private settingLabel(st: Setting): string {
    return `${st.size} px・${this.t(preprocessLabelKey(st.preprocess))}`;
  }

  /** Switch to a setting and method found by the search. */
  private applySetting({ setting, row }: SettingPick) {
    if (this.loading !== null) return;
    if (setting.preprocess !== this.preprocess) writePreprocess(localStorage, this.datasetPath, setting.preprocess);
    if (setting.size !== this.size) {
      this.minArea = scaleMinArea(this.minArea, this.size, setting.size);
      this.size = setting.size;
      writeResolution(localStorage, setting.size);
    }
    this.methodId = row.method;
    this.session = null;
    this.cancelCompare();
    this.renderShell();
    void this.analyze();
  }

  /** The search's outcome for this dataset: the setting to use, and the best method of each. */
  private searchView(name: (id: string) => string): HTMLElement[] {
    const s = this.search;
    if (!s || s.dataset !== this.dataset.path || s.exclude !== this.exclusions.join("\u0001")) return [];
    const rec = recommendSetting(s.results);
    const current = (p: SettingPick) =>
      p.setting.size === this.size && p.setting.preprocess === this.preprocess && p.row.method === this.methodId;
    const tied = new Set(rec?.contenders ?? []);
    const stale = scaleMinArea(s.minArea, s.size, this.size) !== this.minArea || s.allowedFpr !== this.allowedFpr;
    const label = (p: SettingPick) => `${this.settingLabel(p.setting)}・${name(p.row.method)}`;
    const others = rec ? rec.contenders.length - 1 : 0;
    const why = !rec
      ? ""
      : {
          clear: () => this.t("searchClear"),
          fastest: () => this.t("searchTiedFastest", { n: others }),
          accurate: () => this.t("searchTiedAccurate", { n: others }),
          faster: () => this.t("searchFaster", { best: label(rec.mostAccurate), n: others, times: rec.speedup.toFixed(1) }),
        }[rec.reason]();
    const picks = bestPerSetting(s.results);
    const table = h(
      "table",
      { class: "compare-table search-table" },
      h(
        "thead",
        {},
        h("tr", {}, ...["searchColSetting", "searchColMethod", "colAccuracy", "inferShort"].map((k) => h("th", {}, this.t(k as MessageKey)))),
      ),
      h(
        "tbody",
        {},
        ...picks.map((p) => {
          const inContention = [...tied].some((c) => sameSetting(c.setting, p.setting) && c.row.method === p.row.method);
          return h(
            "tr",
            {
              class: [current(p) ? "selected" : "", inContention ? "tie-best" : ""].join(" ").trim(),
              title: this.t("searchRowHint"),
              onclick: () => this.applySetting(p),
            },
            h("td", {}, this.settingLabel(p.setting)),
            h("td", {}, name(p.row.method)),
            h("td", { class: "num" }, pct(p.row.accuracy), h("span", { class: "ci" }, ciRange(p.row.ci.accuracy))),
            h("td", { class: "num" }, fmt(p.row.inferMs, 1, " ms")),
          );
        }),
      ),
    );
    return [
      h(
        "div",
        { class: "recommend search-result" },
        h("h3", {}, this.t("searchTitle")),
        rec
          ? h(
              "p",
              {},
              h("strong", {}, `${this.t("recommendLabel")}: ${label(rec.pick)}`),
              ` — ${this.t("colAccuracy")} ${pct(rec.pick.row.accuracy)} (${this.t("ciLabel")} ${ciRange(rec.pick.row.ci.accuracy)})、${this.t("inferShort")} ${fmt(rec.pick.row.inferMs, 1, " ms")}`,
            )
          : h("p", { class: "muted" }, this.t("searchNoLabels")),
        why ? h("p", { class: "hint" }, why) : null,
        stale ? h("p", { class: "search-stale" }, this.t("searchStale")) : null,
        s.errors.length ? h("p", { class: "error-text" }, this.t("searchErrors", { list: s.errors.join("、") })) : null,
        rec
          ? current(rec.pick)
            ? h("span", { class: "muted" }, this.t("searchInUse"))
            : h("button", { class: "small", onclick: () => this.applySetting(rec.pick) }, this.t("searchApply"))
          : null,
        h("div", { class: "table-wrap" }, table),
      ),
    ];
  }

  private cancelCompare() {
    this.compareToken++;
    this.compareProgress = null;
    this.compareErrors = [];
  }

  private compareRows(): CompareRow[] {
    const rows = this.methods.flatMap((m) => {
      const r = this.store.get(m.id, this.dataset.path, this.options);
      return r ? [this.rowCache.get(r, this.minArea, this.allowedFpr)] : [];
    });
    return sortRows(rows, this.compareSort.key, this.compareSort.dir);
  }


  private selectMethod(id: string) {
    if (id === this.methodId || this.loading !== null) return;
    this.methodId = id;
    this.renderMethods();
    this.renderGuide();
    // The comparison marks the method in use (selected row, recommendation).
    this.renderCompare();
    void this.analyze();
  }

  private get datasets(): DatasetInfo[] {
    return this.catalog.entries.map((e) => e.info);
  }

  private get dataset(): DatasetInfo {
    return this.datasets.find((d) => d.path === this.datasetPath) ?? this.datasets[0];
  }

  private selectDataset(path: string) {
    this.datasetPath = path;
    this.imageIdx = 0;
    this.trainSel = null;
    this.session = null;
    this.cancelCompare();
    this.cancelSearch();
    this.renderShell();
    if (this.dataset) void this.analyze();
  }

  private async openFolder() {
    const folder = await this.pickFolder();
    if (!folder) return;
    try {
      const added = await this.catalog.open(folder);
      this.notices = [];
      this.selectDataset(added[0].info.path);
    } catch (e) {
      this.notices = [this.t("folderOpenFailed", { path: folder, error: String(e) })];
      this.renderShell();
    }
  }

  private removeDataset() {
    this.catalog.remove(this.datasetPath);
    this.selectDataset(this.datasets[0]?.path ?? "");
  }

  /** Save the current results (CSV, and optionally images) into a new folder the user picks. */
  private async exportResults(): Promise<void> {
    const s = this.session;
    if (!s || this.exporting) return;
    const dir = await this.pickFolder();
    if (!dir) return;
    this.exporting = true;
    this.exportFolder = null;
    const at = new Date();
    const tr = (k: MessageKey) => this.t(k);
    const methodName = (id: string) => {
      const m = this.methods.find((x) => x.id === id);
      return m ? localize(m.name, this.lang) : id;
    };
    // Snapshot now: sliders may move while the images are written.
    const methodId = this.methodId;
    const dataset = this.dataset;
    const evals = s.evaluateAll();
    const scores = s.imageScores();
    const threshold = s.threshold;
    const total = this.exportImages ? evals.length : 0;
    const progress = (done: number) => {
      this.exportMessage = { text: this.t("exportProgress", { done, total }), error: false };
      this.refreshStatus();
    };
    const tables: ExportFile[] = [
      { path: "images.csv", text: toCsv(imageTable(s, tr)) },
      { path: "comparison.csv", text: toCsv(comparisonTable(this.compareRows(), methodName, tr)) },
      {
        path: "settings.csv",
        text: toCsv(
          settingsTable(
            {
              dataset: dataset.name,
              datasetPath: dataset.path,
              method: methodName(methodId),
              methodId,
              size: this.size,
              preprocess: this.preprocess,
              session: s,
              exportedAt: at,
            },
            tr,
          ),
        ),
      },
      ...this.checkFiles(s, methodName, tr),
    ];
    let folder: string | null = null;
    try {
      progress(0);
      folder = await this.engine.exportCreate(dir, exportFolderName(dataset.name, methodId, at));
      await this.engine.exportWrite(folder, tables);
      const aspect = s.result.aspect ?? 1;
      for (let start = 0; start < total; start += EXPORT_BATCH) {
        const batch: ExportFile[] = [];
        for (let i = start; i < Math.min(total, start + EXPORT_BATCH); i++) {
          const e = evals[i];
          const input = await decodePng(e.image.input_png);
          const caption = this.t("exportCaption", {
            image: e.image.image,
            verdict: e.judgement.label,
            expected: e.image.expected ?? this.t("na"),
            score: scores[i].score.toFixed(3),
            method: methodName(methodId),
            threshold: threshold.toFixed(3),
          });
          batch.push({
            path: imageFileName(i, e.image.image, total),
            base64: exportImagePng(input, e.image.anomaly_map, e.judgement.mask, e.judgement.bboxes, e.image.gt_mask, caption, aspect),
          });
        }
        await this.engine.exportWrite(folder, batch);
        progress(Math.min(total, start + EXPORT_BATCH));
      }
      this.exportMessage = { text: this.t("exportDone", { path: folder }), error: false };
      this.exportFolder = folder;
    } catch (e) {
      // Leave no half-written folder behind to be mistaken for a finished export.
      const gone = folder === null || (await this.engine.exportDiscard(folder).catch(() => false));
      const failed = this.t("exportFailed", { error: String(e) });
      this.exportMessage = {
        text: folder === null ? failed : `${failed} ${gone ? this.t("exportDiscarded") : this.t("exportLeft", { path: folder })}`,
        error: true,
      };
    } finally {
      this.exporting = false;
      this.refreshStatus();
    }
  }

  private async revealExport(): Promise<void> {
    if (!this.exportFolder) return;
    try {
      await this.engine.exportReveal(this.exportFolder);
    } catch (e) {
      this.exportMessage = { text: this.t("exportRevealFailed", { error: String(e) }), error: true };
      this.refreshStatus();
    }
  }

  // --- layout ------------------------------------------------------------

  private renderShell(): void {
    const canvas = () => h("canvas", { width: VIEW_SIZE, height: VIEW_SIZE, class: "view-canvas" });
    const views = { input: canvas(), heatmap: canvas(), detected: canvas() };
    const threshold = h("input", { type: "range", min: 0, max: 1, step: 0.005, value: 0.5 });
    const minArea = h("input", { type: "range", min: 1, max: maxMinArea(this.size), step: 1, value: this.minArea });
    threshold.addEventListener("input", () => {
      this.session?.setThreshold(Number(threshold.value));
      this.syncSliders();
      this.update();
    });
    minArea.addEventListener("input", () => {
      this.minArea = Number(minArea.value);
      this.session?.setMinArea(this.minArea);
      this.syncSliders();
      this.update();
    });
    // The comparison re-judges every method, so refresh it once the slider is released.
    minArea.addEventListener("change", () => this.renderCompare());
    const autoButton = h("button", { class: "link-button", onclick: () => (this.session?.useAuto(), this.syncSliders(), this.update()) }, this.t("useAuto"));
    const histogram = h("canvas", { class: "histogram", title: this.t("histogramClick") });
    const pick = (ev: PointerEvent) => {
      if (!this.session) return;
      const rect = histogram.getBoundingClientRect();
      const plotW = rect.width - HIST_PAD.left - HIST_PAD.right;
      this.session.setThreshold(thresholdFromX(ev.clientX - rect.left, HIST_PAD.left, plotW));
      this.syncSliders();
      this.update();
    };
    histogram.addEventListener("pointerdown", (ev) => (histogram.setPointerCapture(ev.pointerId), pick(ev)));
    histogram.addEventListener("pointermove", (ev) => histogram.hasPointerCapture(ev.pointerId) && pick(ev));
    const gtToggle = h("input", { type: "checkbox", checked: this.showGt });
    gtToggle.addEventListener("change", () => ((this.showGt = gtToggle.checked), this.update()));

    this.refs = {
      threshold,
      thresholdValue: h("span", { class: "value" }),
      minArea,
      minAreaValue: h("span", { class: "value" }),
      autoValue: h("span", { class: "value auto" }),
      autoButton,
      metrics: h("dl", { class: "metrics" }),
      summary: h("dl", { class: "metrics" }),
      images: h("ul", { class: "image-list" }),
      listTabs: h("div", { class: "list-tabs", role: "tablist" }),
      histogramHint: h("p", { class: "hint" }),
      listLegend: h("p", { class: "list-legend" }),
      listHead: h("div", { class: "image-head", "aria-hidden": "true" }),
      guide: h("div", { class: "guide-body" }),
      datasetInfo: h("div", { class: "muted" }),
      compare: h("div", { class: "compare-body" }),
      methods: h("div", { class: "method-list", role: "radiogroup" }),
      views,
      viewTitle: h("h2", {}),
      histogram,
      histogramLegend: h("div", { class: "histogram-legend" }),
      overlay: h("div", { class: "overlay", hidden: true }),
      error: h("div", { class: "error", hidden: true }),
      exportButton: h("button", { class: "action", onclick: () => void this.exportResults() }, this.t("exportRun")),
      exportStatus: h("p", { class: "export-status" }),
      revealButton: h("button", { class: "small", onclick: () => void this.revealExport() }, this.t("exportReveal")),
    };
    const exportImages = h("input", { type: "checkbox", checked: this.exportImages });
    exportImages.addEventListener("change", () => (this.exportImages = exportImages.checked));

    const datasetSelect = h("select", { "aria-label": this.t("dataset"), disabled: this.datasets.length === 0 });
    const current = this.dataset?.path;
    for (const [source, label] of [["samples", "groupSamples"], ["added", "groupAdded"]] as const) {
      const entries = this.catalog.entries.filter((e) => e.source === source);
      if (entries.length === 0) continue;
      datasetSelect.append(
        h("optgroup", { label: this.t(label) },
          ...entries.map((e) => h("option", { value: e.info.path, selected: e.info.path === current, title: e.info.path }, e.info.name)),
        ),
      );
    }
    datasetSelect.addEventListener("change", () => this.selectDataset(datasetSelect.value));
    const isAdded = this.catalog.entries.some((e) => e.info.path === current && e.source === "added");
    const folderButtons = h(
      "div",
      { class: "folder-buttons" },
      h("button", { class: "small", onclick: () => void this.openFolder() }, this.t("openFolder")),
      isAdded ? h("button", { class: "small", onclick: () => this.removeDataset() }, this.t("removeFolder")) : null,
    );

    const view = (key: keyof typeof views, label: MessageKey) =>
      h("figure", { class: "view" }, views[key], h("figcaption", {}, this.t(label)));

    this.host.replaceChildren(
      h(
        "header",
        { class: "app-header" },
        h("h1", {}, this.t("appTitle"), h("span", { class: "subtitle" }, ` | ${this.t("appSubtitle")}`)),
        h("button", { class: "lang", onclick: () => this.toggleLang() }, this.t("language")),
      ),
      this.refs.error,
      h(
        "main",
        { class: "grid" },
        h(
          "section",
          { class: "panel side" },
          h("h2", {}, this.t("datasetPanel")),
          h("label", { class: "field" }, h("span", {}, this.t("dataset")), datasetSelect),
          folderButtons,
          this.resolutionField(),
          this.preprocessField(),
          ...this.notices.map((n) => h("div", { class: "notice" }, n)),
          this.refs.datasetInfo,
          h("h3", {}, this.t("method")),
          this.refs.methods,
          this.refs.listTabs,
          this.refs.listLegend,
          this.refs.listHead,
          this.refs.images,
        ),
        h(
          "section",
          { class: "panel center" },
          this.refs.viewTitle,
          h("div", { class: "views" }, view("input", "input"), view("heatmap", "heatmap"), view("detected", "detected")),
          h("label", { class: "check" }, gtToggle, " ", this.t("groundTruth"), h("span", { class: "legend gt" }), h("span", { class: "legend box" }), this.t("detected")),
          h("h3", {}, this.t("histogramTitle")),
          this.refs.histogramHint,
          this.refs.histogram,
          this.refs.histogramLegend,
          this.refs.overlay,
        ),
        h(
          "section",
          { class: "panel metrics-panel" },
          h("h2", {}, this.t("metricsPanel")),
          h("label", { class: "slider" }, h("span", {}, this.t("threshold")), this.refs.thresholdValue, threshold),
          h("div", { class: "auto-row", title: this.t("autoThresholdHint") }, h("span", {}, `${this.t("autoThreshold")}: `), this.refs.autoValue, autoButton),
          this.allowedFprField(),
          h("label", { class: "slider" }, h("span", {}, this.t("minArea")), this.refs.minAreaValue, minArea),
          h("hr", {}),
          this.refs.metrics,
          h("h3", {}, this.t("datasetSummary")),
          this.refs.summary,
          this.exportSection(exportImages),
        ),
        h("section", { class: "panel guide" }, h("h2", {}, this.t("guidePanel")), this.refs.guide),
        h(
          "section",
          { class: "panel compare" },
          h("h2", {}, this.t("comparePanel")),
          h("p", { class: "hint" }, this.t("compareHint")),
          this.refs.compare,
        ),
      ),
    );
    this.renderDatasetInfo();
    this.renderMethods();
    this.renderGuide();
    this.syncSliders();
    this.update();
    this.renderCompare();
    this.refreshStatus();
  }

  private toggleLang() {
    this.lang = this.lang === "ja" ? "en" : "ja";
    localStorage.setItem("kizuki.lang", this.lang);
    document.documentElement.lang = this.lang;
    if (this.setup) this.renderSetup();
    else this.renderShell();
  }

  /** Python is missing or incomplete: show the script to run and a re-check button. */
  private renderSetup(): void {
    const setup = this.setup!;
    const d = describeSetup(setup.status);
    const copy = h("button", { class: "small" }, this.t("setupCopy"));
    copy.addEventListener("click", () => {
      void navigator.clipboard.writeText(d.command ?? "").then(() => (copy.textContent = this.t("setupCopied")));
    });
    const recheck = h(
      "button",
      { class: "action", disabled: setup.checking, onclick: () => void this.recheckSetup() },
      setup.checking ? this.t("setupChecking") : this.t("setupRecheck"),
    );
    this.host.replaceChildren(
      h(
        "header",
        { class: "app-header" },
        h("h1", {}, this.t("appTitle"), h("span", { class: "subtitle" }, ` | ${this.t("appSubtitle")}`)),
        h("button", { class: "lang", onclick: () => this.toggleLang() }, this.t("language")),
      ),
      h(
        "main",
        { class: "setup" },
        h(
          "section",
          { class: "panel setup-card" },
          h("h2", {}, this.t("setupTitle")),
          h("p", { class: "setup-reason" }, this.t(d.reason.key, d.reason.vars)),
          d.command === null ? null : h("p", {}, this.t("setupHowTo")),
          d.command === null ? null : h("div", { class: "setup-command" }, h("code", {}, d.command), copy),
          d.detail
            ? h("details", {}, h("summary", {}, this.t("setupDetail")), h("pre", { class: "setup-detail" }, d.detail))
            : null,
          setup.retried && !setup.checking && d.command !== null ? h("p", { class: "notice" }, this.t("setupStillNotReady")) : null,
          h("div", { class: "setup-actions" }, recheck),
        ),
      ),
    );
  }

  private async recheckSetup(): Promise<void> {
    if (!this.setup) return;
    this.setup = { ...this.setup, checking: true };
    this.renderSetup();
    const status = await this.engine.environment();
    if (status.ready) {
      await this.start();
      return;
    }
    this.setup = { status, checking: false, retried: true };
    this.renderSetup();
  }

  private renderDatasetInfo() {
    const d = this.dataset;
    const fit = this.session?.result.fit;
    this.refs.datasetInfo.replaceChildren(
      ...(d
        ? [
            h("div", {}, this.t("trainCount", { n: d.train_count })),
            h("div", {}, this.t("testCount", { n: d.test.length })),
            ...(fit ? [h("div", {}, this.t("analysisSize", { w: fit.width, h: fit.height }))] : []),
          ]
        : [h("div", { class: "notice" }, this.t("noDatasetsHint"))]),
    );
  }

  private resolutionField(): HTMLElement {
    const select = h("select", { "aria-label": this.t("resolution"), disabled: this.datasets.length === 0 });
    for (const size of RESOLUTIONS) select.append(h("option", { value: size, selected: size === this.size }, `${size} px`));
    select.addEventListener("change", () => this.setResolution(Number(select.value)));
    return h("label", { class: "field", title: this.t("resolutionHint") }, h("span", {}, this.t("resolution")), select);
  }

  private get preprocess(): Preprocess {
    return readPreprocess(localStorage, this.datasetPath);
  }

  private get options(): AnalysisOptions {
    return { size: this.size, preprocess: this.preprocess, exclude: this.exclusions };
  }

  /** Training images of the current dataset the user left out of the fit. */
  private get exclusions(): string[] {
    return readExclusions(localStorage, this.datasetPath);
  }

  /** Leave training images out of (or back in) every method's fit, and re-fit. */
  private setExclusions(names: string[]) {
    writeExclusions(localStorage, this.datasetPath, names);
    this.session = null;
    this.cancelCompare();
    this.renderCompare();
    void this.analyze();
  }

  /** "N training images left out [put all back]", shown above either list. */
  private exclusionNote(): HTMLElement | null {
    const n = this.session?.result.fit.excluded.length ?? 0;
    if (n === 0) return null;
    return h(
      "span",
      { class: "exclusion-note" },
      this.t("trainExcludedNote", { n }),
      h("button", { class: "link", onclick: () => this.setExclusions([]) }, this.t("trainRestoreAll")),
    );
  }

  private preprocessField(): HTMLElement {
    const select = h("select", { "aria-label": this.t("preprocess"), disabled: this.datasets.length === 0 });
    for (const p of PREPROCESSING) {
      select.append(h("option", { value: p, selected: p === this.preprocess }, this.t(preprocessLabelKey(p))));
    }
    select.addEventListener("change", () => this.setPreprocess(select.value as Preprocess));
    return h("label", { class: "field", title: this.t("preprocessHint") }, h("span", {}, this.t("preprocess")), select);
  }

  private setPreprocess(p: Preprocess) {
    if (p === this.preprocess) return;
    writePreprocess(localStorage, this.datasetPath, p);
    this.session = null;
    this.cancelCompare();
    this.renderShell();
    void this.analyze();
  }

  private allowedFprField(): HTMLElement {
    const select = h("select", { "aria-label": this.t("allowedFpr") });
    for (const rate of ALLOWED_FPRS) {
      const label = rate === 0 ? this.t("allowedFprZero") : `${Math.round(rate * 100)}%`;
      select.append(h("option", { value: rate, selected: rate === this.allowedFpr }, label));
    }
    select.addEventListener("change", () => {
      this.allowedFpr = Number(select.value);
      writeAllowedFpr(localStorage, this.allowedFpr);
      this.session?.setAllowedFpr(this.allowedFpr);
      this.syncSliders();
      this.update();
      this.renderCompare();
    });
    return h("label", { class: "field inline", title: this.t("allowedFprHint") }, h("span", {}, this.t("allowedFpr")), select);
  }

  private setResolution(size: number) {
    if (size === this.size) return;
    this.minArea = scaleMinArea(this.minArea, this.size, size);
    this.size = size;
    writeResolution(localStorage, size);
    this.session = null;
    this.cancelCompare();
    this.renderShell();
    void this.analyze();
  }

  private renderMethods() {
    this.refs.methods.replaceChildren(
      ...this.methods.map((m) => {
        const input = h("input", { type: "radio", name: "method", value: m.id, checked: m.id === this.methodId });
        input.addEventListener("change", () => this.selectMethod(m.id));
        return h("label", { class: "method" }, input, h("span", {}, localize(m.name, this.lang)));
      }),
    );
  }

  private renderGuide() {
    const m = this.methods.find((x) => x.id === this.methodId);
    if (!m) return this.refs.guide.replaceChildren();
    const list = (items: string[]) => h("ul", {}, ...items.map((s) => h("li", {}, s)));
    this.refs.guide.replaceChildren(
      h("h3", { class: "method-name" }, localize(m.name, this.lang)),
      h("p", {}, h("strong", {}, `${this.t("summary")}: `), localize(m.summary, this.lang)),
      h("p", {}, h("strong", {}, `${this.t("algorithm")}: `), localize(m.algorithm, this.lang)),
      h("div", { class: "pros-cons" },
        h("div", {}, h("h4", { class: "pros" }, this.t("pros")), list(localize(m.pros, this.lang) ?? [])),
        h("div", {}, h("h4", { class: "cons" }, this.t("cons")), list(localize(m.cons, this.lang) ?? [])),
      ),
    );
  }

  // --- dynamic parts -----------------------------------------------------

  private drawScores(selected: number) {
    const s = this.session;
    if (!s) return;
    const scores = s.imageScores();
    const normal = scores.filter((x) => x.expected === "OK").map((x) => x.score);
    const defect = scores.filter((x) => x.expected === "NG").map((x) => x.score);
    this.refs.histogramHint.textContent = this.t("histogramHint");
    drawHistogram(this.refs.histogram, {
      normal,
      defect,
      threshold: s.threshold,
      auto: s.autoThreshold(),
      selected: scores[selected]?.score ?? null,
    });
    const item = (cls: string, text: string) => h("span", { class: "item" }, h("span", { class: `swatch ${cls}` }), text);
    this.refs.histogramLegend.replaceChildren(
      item("normal", this.t("histogramNormal", { n: normal.length })),
      item("defect", this.t("histogramDefect", { n: defect.length })),
      item("threshold", this.t("histogramThreshold")),
      item("auto", this.t("histogramAuto")),
      item("selected", this.t("histogramSelected")),
    );
  }

  /** The score chart while checking the training images: their held-out scores and the outlier line. */
  private drawTrainingScores(s: Session, scores: number[], fence: number | null, selected: TrainingRow) {
    const excluded = s.excludedScores();
    this.refs.histogramHint.textContent = this.t("trainHistogramHint");
    drawHistogram(this.refs.histogram, {
      normal: scores,
      defect: excluded,
      threshold: s.threshold,
      auto: s.autoThreshold(),
      selected: selected.score,
      fence,
    });
    const item = (cls: string, text: string) => h("span", { class: "item" }, h("span", { class: `swatch ${cls}` }), text);
    this.refs.histogramLegend.replaceChildren(
      item("normal", this.t("trainHistogramKept", { n: scores.length })),
      ...(excluded.length > 0 ? [item("defect", this.t("trainHistogramExcluded", { n: excluded.length }))] : []),
      ...(fence !== null ? [item("fence", this.t("trainFence"))] : []),
      item("threshold", this.t("histogramThreshold")),
      item("auto", this.t("histogramAuto")),
      item("selected", this.t("histogramSelected")),
    );
  }

  private syncSliders() {
    const s = this.session;
    const r = this.refs;
    r.threshold.value = String(s?.threshold ?? 0.5);
    r.thresholdValue.textContent = fmt(s?.threshold ?? null);
    r.minArea.value = String(this.minArea);
    r.minAreaValue.textContent = `${this.minArea} px`;
    r.autoValue.textContent = fmt(s?.autoThreshold() ?? null);
    r.autoButton.hidden = !s || s.auto;
    r.threshold.disabled = !s;
    r.minArea.disabled = !s;
  }

  private refreshStatus() {
    const r = this.refs;
    r.overlay.hidden = this.loading === null;
    r.overlay.textContent = this.loading ?? "";
    r.error.hidden = this.error === null;
    r.error.textContent = this.error ?? "";
    for (const input of r.methods.querySelectorAll("input")) input.disabled = this.loading !== null;
    r.exportButton.disabled = this.exporting || this.loading !== null || !this.session;
    r.exportStatus.hidden = this.exportMessage === null;
    r.exportStatus.textContent = this.exportMessage?.text ?? "";
    r.exportStatus.classList.toggle("error-text", this.exportMessage?.error ?? false);
    r.revealButton.hidden = this.exportFolder === null || this.exporting;
  }

  private update() {
    this.refreshStatus();
    this.renderListTabs();
    const s = this.session;
    if (!s) return;
    this.renderSummary(s);
    if (this.listMode === "train") this.updateTraining(s);
    else if (this.listMode === "labels") this.updateLabels(s);
    else this.updateTest(s);
  }

  private methodName(id: string): string {
    return localize(this.methods.find((m) => m.id === id)?.name ?? { en: id }, this.lang);
  }

  /**
   * Auto-threshold sessions of the analysed methods that tell defects apart well
   * (see `trustedMethods`), for the checks that combine methods.
   */
  private consensusSessions(): { analysed: number; trusted: Session[] } {
    if (!this.dataset) return { analysed: 0, trusted: [] };
    const sessions = this.methods.flatMap((m) => {
      const r = this.store.get(m.id, this.dataset.path, this.options);
      return r ? [this.sessionCache.get(r, this.minArea, this.allowedFpr)] : [];
    });
    const rows = sessions.map((x) => this.rowCache.get(x.result, this.minArea, this.allowedFpr));
    const trusted = new Set(trustedMethods(rows));
    return { analysed: sessions.length, trusted: sessions.filter((x) => trusted.has(x.result.fit.method)) };
  }

  private trainingInputs(trusted: Session[]) {
    return trusted
      .filter((x) => x.result.fit.train_names !== null)
      .map((x) => ({
        method: x.result.fit.method,
        names: x.result.fit.train_names!,
        scores: x.calibrationScores(),
        excludedNames: x.result.fit.excluded,
        excludedScores: x.excludedScores(),
      }));
  }

  private labelInputs(trusted: Session[]) {
    return trusted.map((x) => ({
      method: x.result.fit.method,
      threshold: x.threshold,
      typicalNormal: typicalNormal(x.calibrationScores()),
      images: x.imageScores(),
    }));
  }

  /** CSV files of the two checks for an export: what the check tabs show (all methods once compared). */
  private checkFiles(s: Session, methodName: (id: string) => string, tr: (k: MessageKey) => string): ExportFile[] {
    const files: ExportFile[] = [];
    const { analysed, trusted } = this.consensusSessions();
    const names = s.result.fit.train_names;
    if (names) {
      const rows = inspectTraining(names, s.calibrationScores(), { names: s.result.fit.excluded, scores: s.excludedScores() });
      const votes = analysed >= 2 ? trainingConsensus(this.trainingInputs(trusted)) : null;
      files.push({ path: "training_check.csv", text: toCsv(trainingCheckTable(rows, votes, methodName, tr)) });
    }
    if (analysed >= 2) {
      const votes = labelConsensus(this.labelInputs(trusted));
      if (votes.length > 0) files.push({ path: "label_check.csv", text: toCsv(labelCheckTable(votes, methodName, tr)) });
    }
    return files;
  }

  /**
   * Asks to compare all methods (or shows its progress) when a check needs them:
   * before any result with `analysed` < 2, else as a note above a partial tally.
   */
  private needCompare(analysed: number): HTMLElement {
    const total = this.methods.length;
    return h(
      "li",
      { class: `need-compare${analysed >= 2 ? " partial" : ""}` },
      h(
        "span",
        { class: "muted" },
        analysed >= 2 ? this.t("consensusPartial", { n: analysed, total }) : this.t("consensusNeedCompare"),
      ),
      this.compareProgress
        ? h("span", { class: "progress" }, this.compareProgress)
        : h(
            "button",
            { class: analysed >= 2 ? "link" : "action", onclick: () => void this.compareAll() },
            this.t(analysed >= 2 ? "consensusRunRest" : "consensusRunCompare"),
          ),
    );
  }

  /** The partial-tally note to put above a check's rows, if some methods are not analysed yet. */
  private partialNote(analysed: number): HTMLElement[] {
    return analysed < this.methods.length ? [this.needCompare(analysed)] : [];
  }

  /** "Methods: a, b, c" as a metrics value, with the count. */
  private methodList(ids: string[], of: number): string {
    return ids.length === 0 ? `${this.t("none")} (0/${of})` : `${ids.map((id) => this.methodName(id)).join(this.t("listSeparator"))} (${ids.length}/${of})`;
  }

  private renderListTabs() {
    const tab = (mode: ListMode, label: MessageKey) =>
      h(
        "button",
        {
          class: `list-tab${this.listMode === mode ? " active" : ""}`,
          role: "tab",
          "aria-selected": this.listMode === mode ? "true" : "false",
          onclick: () => this.setListMode(mode),
        },
        this.t(label),
      );
    this.refs.listTabs.replaceChildren(tab("test", "imageList"), tab("train", "trainCheck"), tab("labels", "labelCheck"));
  }

  private setListMode(mode: ListMode) {
    if (mode === this.listMode) return;
    this.listMode = mode;
    // Start the checks at the most suspicious image.
    if (mode === "train") this.trainSel = null;
    if (mode === "labels") this.labelSel = null;
    this.update();
  }

  private get trainKey(): string {
    return `${this.datasetPath}|${this.size}|${this.preprocess}`;
  }

  /** Fetch the training images for the check (once per dataset and options). */
  private async loadTrainImages(): Promise<void> {
    const key = this.trainKey;
    if (this.trainImages?.key === key || this.trainLoading === key) return;
    this.trainLoading = key;
    try {
      const images = await this.engine.trainImages(this.dataset.path, this.options);
      if (this.trainKey === key) this.trainImages = { key, images };
    } catch (e) {
      if (this.trainKey === key) this.setError(e);
    } finally {
      if (this.trainLoading === key) this.trainLoading = null;
    }
    this.update();
  }

  /** The training images ranked by their held-out score, with outliers to look at. */
  private updateTraining(s: Session) {
    const fit = s.result.fit;
    const imgs = this.trainImages?.key === this.trainKey ? this.trainImages.images : null;
    const scopeButton = (scope: "method" | "all", label: string) =>
      h(
        "button",
        {
          class: `scope${this.trainScope === scope ? " active" : ""}`,
          "aria-pressed": this.trainScope === scope ? "true" : "false",
          onclick: () => ((this.trainScope = scope), (this.trainSel = null), this.update()),
        },
        label,
      );
    const consensus = this.trainScope === "all" ? this.consensusSessions() : null;
    this.refs.listLegend.replaceChildren(
      h(
        "span",
        { class: "scope-switch" },
        scopeButton("method", this.t("trainScopeMethod")),
        scopeButton("all", this.t("trainScopeAll")),
      ),
      this.t(this.trainScope === "all" ? "trainLegendAll" : "trainLegend") +
        (fit.calibration.strategy === "in_sample" ? ` ${this.t("trainInSample")}` : ""),
      ...[this.exclusionNote()].filter((x): x is HTMLElement => x !== null),
    );
    this.refs.listHead.replaceChildren(
      h("span", {}, this.t("imageHeader")),
      h("span", {}, this.t(this.trainScope === "all" ? "consensusVotesHeader" : "trainScoreHeader")),
      h("span", {}, this.t("trainCheckHeader")),
    );
    const byName = new Map((imgs ?? []).map((im) => [im.image, im]));
    // An older engine sends no names: then the maps follow the training images' order.
    const names = fit.train_names ?? (imgs && imgs.length === s.trainingCount ? imgs.map((im) => im.image) : null);
    if (!imgs || !names || ![...names, ...fit.excluded].every((n) => byName.has(n))) {
      this.drawScores(-1);
      this.refs.images.replaceChildren(h("li", { class: "muted" }, this.t("trainLoading")));
      void this.loadTrainImages();
      return;
    }
    const scores = s.calibrationScores();
    const rows = inspectTraining(names, scores, { names: fit.excluded, scores: s.excludedScores() });
    const fence = upperFence(scores);
    let votes: TrainingVotes[] | null = null;
    if (consensus && consensus.analysed >= 2) {
      votes = trainingConsensus(this.trainingInputs(consensus.trusted)).filter((v) => byName.has(v.image));
    }
    const order = votes ? votes.map((v) => v.image) : rows.map((r) => r.image);
    const sel = order.includes(this.trainSel ?? "") ? this.trainSel! : order[0];
    // While all methods are still to be compared, keep "none chosen" so the top row is picked afterwards.
    if (!consensus || votes) this.trainSel = sel;
    const row = rows.find((r) => r.image === sel)!;
    this.drawTrainingScores(s, scores, fence, row);
    if (consensus && !votes) this.refs.images.replaceChildren(this.needCompare(consensus.analysed));
    else if (votes && consensus)
      this.refs.images.replaceChildren(
        ...this.partialNote(consensus.analysed),
        ...votes.map((v) => h("li", {}, this.votesItem(v))),
      );
    else this.refs.images.replaceChildren(...rows.map((r) => h("li", {}, this.trainingItem(s, r))));
    const vote = votes?.find((v) => v.image === row.image) ?? null;

    const img = byName.get(row.image)!;
    const map = s.trainingMap(row.index, row.excluded);
    const j = s.judgeTraining(row.index, row.excluded);
    this.refs.viewTitle.replaceChildren(
      `${this.t("trainCheck")} — ${img.image}`,
      h("span", { class: "muted" }, `  ${this.t(row.excluded ? "trainViewNoteExcluded" : "trainViewNote")}`),
    );
    const aspect = s.result.aspect ?? 1;
    drawHeatmap(this.refs.views.heatmap, map.data, map.width, map.height, aspect);
    const token = this.token;
    void decodePng(img.input_png).then((input) => {
      if (token !== this.token || this.listMode !== "train" || sel !== (this.trainSel ?? sel)) return;
      drawInput(this.refs.views.input, input, aspect);
      drawDetected(this.refs.views.detected, input, j.mask, j.bboxes, null, aspect);
    });

    const dl = (label: string, value: Node | string, cls = "") => [h("dt", {}, label), h("dd", { class: cls }, value)];
    const exclusions = fit.excluded;
    const toggle = h(
      "button",
      {
        class: "action exclude-toggle",
        disabled: this.loading !== null || (!row.excluded && s.trainingCount <= 1),
        onclick: () => this.setExclusions(toggled(exclusions, row.image)),
      },
      this.t(row.excluded ? "trainRestore" : "trainExclude"),
    );
    const facts = row.excluded
      ? [...dl(this.t("trainState"), this.t("trainExcludedState"), "muted"), ...dl(this.t("trainScoreHeader"), fmt(row.score))]
      : [
          ...dl(this.t("trainRank"), `${row.rank} / ${s.trainingCount}`),
          ...dl(this.t("trainScoreHeader"), fmt(row.score), row.outlier ? "bad" : ""),
          ...dl(this.t("trainFence"), fmt(fence)),
          h("dt", { title: this.t("trainSetsAutoHint") }, this.t("trainSetsAuto")),
          h("dd", { class: s.setsAutoThreshold(row.index) ? "bad" : "" }, this.t(s.setsAutoThreshold(row.index) ? "yes" : "no")),
          h("dt", { title: this.t("trainWithoutHint") }, this.t("trainWithout")),
          h("dd", { class: "nowrap" }, this.whatIfValue(s, row.image)),
        ];
    this.refs.metrics.replaceChildren(
      ...(vote ? dl(this.t("consensusFlaggedBy"), this.methodList(vote.flaggedBy, vote.voters), vote.suspicious ? "bad" : "") : []),
      ...dl(this.t("status"), j.label, `status ${j.label.toLowerCase()}`),
      ...facts,
      ...dl(this.t("maxScore"), fmt(j.maxScore)),
      ...dl(this.t("defectArea"), `${j.defectArea} px`),
      h("dd", { class: "full" }, toggle),
    );
  }

  private whatIfKey(image: string): string {
    return JSON.stringify([this.datasetPath, this.methodId, this.options, image]);
  }

  /** "a → b" once the exact what-if fit is in, else a button that starts it. */
  private whatIfValue(s: Session, image: string): Node {
    const got = this.whatIf.get(this.whatIfKey(image));
    if (got === "pending") return h("span", { class: "muted" }, this.t("trainWithoutRunning"));
    if (got && got !== "error") {
      const before = s.autoThreshold();
      const after = s.autoThresholdOf(got);
      return h("span", { class: after < before - 1e-9 ? "good" : "" }, `${fmt(before)} → ${fmt(after)}`);
    }
    return h(
      "span",
      {},
      got === "error" ? h("span", { class: "error-text" }, `${this.t("trainWithoutFailed")} `) : "",
      h("button", { class: "link", onclick: () => void this.runWhatIf(image) }, this.t("trainWithoutRun")),
    );
  }

  /** Re-fit the current method without one more training image (the engine keeps the fit for a real exclusion). */
  private async runWhatIf(image: string): Promise<void> {
    const key = this.whatIfKey(image);
    const opts = { ...this.options, exclude: toggled(this.exclusions, image) };
    this.whatIf.set(key, "pending");
    this.update();
    try {
      this.whatIf.set(key, await this.engine.fit(this.methodId, this.dataset.path, opts));
    } catch (e) {
      this.whatIf.set(key, "error");
      console.error(e);
    }
    this.update();
  }

  private votesItem(v: TrainingVotes): HTMLElement {
    const chip = v.excluded
      ? h("span", { class: "chip off", title: this.t("trainExcludedHint") }, this.t("trainExcludedChip"))
      : v.suspicious
        ? h("span", { class: "chip warn", title: this.t("consensusSuspiciousHint") }, this.t("trainOutlier"))
        : h("span", { class: "chip ok" }, "OK");
    return h(
      "button",
      {
        class: `image-item${v.image === this.trainSel ? " selected" : ""}${v.excluded ? " excluded" : ""}`,
        title: this.methodList(v.flaggedBy, v.voters),
        onclick: () => ((this.trainSel = v.image), this.update()),
      },
      h("span", { class: "name", title: v.image }, ...breakAfterUnderscores(v.image)),
      h("span", { class: "score" }, `${v.flaggedBy.length}/${v.voters}`),
      chip,
    );
  }

  private trainingItem(s: Session, r: TrainingRow): HTMLElement {
    const ng = r.score >= s.threshold;
    const chip = r.excluded
      ? h("span", { class: "chip off", title: this.t("trainExcludedHint") }, this.t("trainExcludedChip"))
      : r.outlier
        ? h("span", { class: "chip warn", title: this.t("trainOutlierHint") }, this.t("trainOutlier"))
        : h("span", { class: `chip ${ng ? "ng" : "ok"}` }, ng ? "NG" : "OK");
    return h(
      "button",
      {
        class: `image-item${r.image === this.trainSel ? " selected" : ""}${r.excluded ? " excluded" : ""}`,
        onclick: () => ((this.trainSel = r.image), this.update()),
      },
      h("span", { class: "name", title: r.image }, ...breakAfterUnderscores(r.image)),
      h("span", { class: "score" }, fmt(r.score)),
      chip,
    );
  }

  private updateTest(s: Session) {
    this.refs.listLegend.replaceChildren(
      this.t("listLegend"),
      ...[this.exclusionNote()].filter((x): x is HTMLElement => x !== null),
    );
    this.refs.listHead.replaceChildren(
      h("span", {}, this.t("imageHeader")),
      h("span", {}, this.t("verdictHeader")),
      h("span", {}, this.t("outcomeHeader")),
    );
    const all = s.evaluateAll();
    const ev = all[this.imageIdx];

    // Image list with verdicts.
    this.refs.images.replaceChildren(
      ...all.map((e, i) => {
        const o = outcome(e.image.expected, e.judgement.label);
        const good = o !== null && isCorrect(o);
        return h(
          "li",
          {},
          h(
            "button",
            { class: `image-item${i === this.imageIdx ? " selected" : ""}`, onclick: () => ((this.imageIdx = i), this.update()) },
            h("span", { class: "name", title: e.image.image }, ...breakAfterUnderscores(e.image.image)),
            h(
              "span",
              { class: `chip ${e.judgement.label.toLowerCase()}`, title: `${this.t("verdictHeader")}: ${e.judgement.label}` },
              e.judgement.label,
            ),
            o === null
              ? h("span", { class: "outcome muted" }, this.t("noLabel"))
              : h(
                  "span",
                  { class: `outcome ${good ? "ok" : "ng"}`, title: `${this.t(OUTCOME_KEYS[o])} (${this.t("expected")}: ${e.image.expected})` },
                  good ? `✓ ${this.t("outcomeCorrect")}` : `✗ ${this.t(OUTCOME_KEYS[o])}`,
                ),
          ),
        );
      }),
    );

    this.renderTestView(s, ev);
  }

  /** The three views and the metrics of test image `ev` (plus `extra` metric rows on top). */
  private renderTestView(s: Session, ev: ReturnType<Session["evaluateAll"]>[number], extra: Node[] = []) {
    const { width, height } = s.result.fit;
    this.refs.viewTitle.replaceChildren(
      `${this.t("viewPanel")} — ${ev.image.image}`,
      ev.image.expected ? h("span", { class: "muted" }, `  (${this.t("expected")}: ${ev.image.expected})`) : "",
    );
    const aspect = s.result.aspect ?? 1;
    drawHeatmap(this.refs.views.heatmap, ev.image.anomaly_map, width, height, aspect);
    this.drawScores(this.imageIdx);
    const token = this.token;
    const imageIdx = this.imageIdx;
    void decodePng(ev.image.input_png).then((input) => {
      if (token !== this.token || imageIdx !== this.imageIdx) return;
      drawInput(this.refs.views.input, input, aspect);
      drawDetected(this.refs.views.detected, input, ev.judgement.mask, ev.judgement.bboxes, this.showGt ? ev.image.gt_mask : null, aspect);
    });

    // Metrics for the selected image.
    const j = ev.judgement;
    const row = (label: string, value: Node | string, cls = "") => [h("dt", {}, label), h("dd", { class: cls }, value)];
    this.refs.metrics.replaceChildren(
      ...extra,
      ...row(this.t("status"), j.label, `status ${j.label.toLowerCase()}`),
      ...row(this.t("expected"), ev.image.expected ?? this.t("na")),
      ...row(this.t("maxScore"), fmt(j.maxScore)),
      ...row(this.t("defectArea"), `${j.defectArea} px`),
      ...row(this.t("regions"), String(j.bboxes.length)),
      ...row(this.t("iou"), fmt(ev.iou)),
      ...row(this.t("inference"), fmt(ev.image.inference_ms, 1, " ms")),
      ...row(this.t("fitTime"), fmt(s.result.fit.fit_ms, 1, " ms")),
    );
  }

  /** Labelled test images ranked by how many trusted methods judge them against their label. */
  private updateLabels(s: Session) {
    this.refs.listLegend.replaceChildren(
      this.t("labelLegend"),
      ...[this.exclusionNote()].filter((x): x is HTMLElement => x !== null),
    );
    this.refs.listHead.replaceChildren(
      h("span", {}, this.t("imageHeader")),
      h("span", {}, this.t("labelHeader")),
      h("span", {}, this.t("consensusVotesHeader")),
    );
    const all = s.evaluateAll();
    const { analysed, trusted } = this.consensusSessions();
    let votes: LabelVotes[] = [];
    if (analysed >= 2) {
      votes = labelConsensus(this.labelInputs(trusted)).filter(
        (v) => v.index < all.length && all[v.index].image.image === v.image,
      );
    }
    if (votes.length === 0) {
      this.refs.images.replaceChildren(analysed >= 2 ? h("li", { class: "muted" }, this.t("labelNone")) : this.needCompare(analysed));
      this.renderTestView(s, all[this.imageIdx]);
      return;
    }
    if (!votes.some((v) => v.index === this.labelSel)) this.labelSel = votes[0].index;
    this.imageIdx = this.labelSel!;
    this.refs.images.replaceChildren(
      ...this.partialNote(analysed),
      ...votes.map((v) =>
        h(
          "li",
          {},
          h(
            "button",
            {
              class: `image-item${v.index === this.labelSel ? " selected" : ""}`,
              title: this.methodList(v.against, v.voters),
              onclick: () => ((this.labelSel = v.index), this.update()),
            },
            h("span", { class: "name", title: v.image }, ...breakAfterUnderscores(v.image)),
            h("span", { class: `chip ${v.expected.toLowerCase()}`, title: `${this.t("expected")}: ${v.expected}` }, v.expected),
            v.suspicious
              ? h("span", { class: "chip warn", title: this.t("labelSuspiciousHint") }, `${this.t("trainOutlier")} ${v.against.length}/${v.voters}`)
              : h("span", { class: "outcome muted" }, `${v.against.length}/${v.voters}`),
          ),
        ),
      ),
    );
    const v = votes.find((x) => x.index === this.labelSel)!;
    const row = (label: string, value: Node | string, cls = "") => [h("dt", {}, label), h("dd", { class: cls }, value)];
    this.renderTestView(s, all[v.index], [
      ...row(this.t("labelAgainst"), this.methodList(v.against, v.voters), v.suspicious ? "bad" : ""),
      ...(v.suspicious ? row(this.t("labelReason"), this.t(v.expected === "NG" ? "labelReasonNg" : "labelReasonOk")) : []),
    ]);
  }

  /** A rate with its 95% interval underneath, small. */
  private withCi(value: string, ci: readonly [number, number] | null): Node {
    if (ci === null) return document.createTextNode(value);
    return h("span", {}, value, h("span", { class: "ci", title: this.t("ciHint") }, `${this.t("ciLabel")} ${ciRange(ci)}`));
  }

  private renderSummary(s: Session) {
    const row = (label: string, value: Node | string, cls = "") => [h("dt", {}, label), h("dd", { class: cls }, value)];
    const sum = s.summary();
    this.refs.summary.replaceChildren(
      ...row(
        this.t("accuracy"),
        this.withCi(sum.accuracy === null ? this.t("na") : `${pct(sum.accuracy)} (${sum.correct}/${sum.labelled})`, sum.accuracyCi),
      ),
      ...row(this.t("recall"), this.withCi(pct(sum.recall), sum.recallCi), "good"),
      ...row(this.t("fpr"), this.withCi(pct(sum.fpr), sum.fprCi), "bad"),
      ...row(this.t("meanIou"), fmt(sum.meanIou)),
      ...row(this.t("pixelAuroc"), fmt(s.result.pixel_auroc ?? null)),
    );
  }

  /**
   * The export controls, folded away by default (remembered): they are used now
   * and then and would push the numbers above out of view. The full description
   * of the files is in the tooltip of the short one.
   */
  private exportSection(exportImages: HTMLInputElement): HTMLElement {
    const details = h(
      "details",
      { class: "export-section" },
      h("summary", {}, this.t("exportPanel")),
      h("p", { class: "hint", title: this.t("exportHint") }, this.t("exportHintShort"), h("span", { class: "info" }, " ⓘ")),
      h("label", { class: "check" }, exportImages, " ", this.t("exportWithImages")),
      h("div", { class: "export-actions" }, this.refs!.exportButton, this.refs!.revealButton),
    ) as HTMLDetailsElement;
    details.open = localStorage.getItem(EXPORT_OPEN_KEY) === "1";
    details.addEventListener("toggle", () => localStorage.setItem(EXPORT_OPEN_KEY, details.open ? "1" : "0"));
    // The status stays visible with the section folded, so a finished export is never missed.
    return h("div", {}, details, this.refs!.exportStatus);
  }

  /** The method to use (accurate first, then fast), with a button to switch to it. */
  private recommendation(rows: CompareRow[], missing: number, name: (id: string) => string): HTMLElement[] {
    const rec = recommend(rows);
    if (!rec) return [];
    const row = rows.find((r) => r.method === rec.method)!;
    const others = rec.contenders.filter((m) => m !== rec.method);
    const list = others.map(name).join("、");
    const why = {
      clear: () => this.t("recommendClear"),
      fastest: () => this.t("recommendTiedFastest", { others: list }),
      accurate: () => this.t("recommendTiedAccurate", { others: list }),
      faster: () => this.t("recommendFaster", { best: name(rec.mostAccurate), others: list, times: rec.speedup.toFixed(1) }),
    }[rec.reason]();
    return [
      h(
        "div",
        { class: "recommend" },
        h(
          "p",
          {},
          h("strong", {}, `${this.t("recommendLabel")}: ${name(rec.method)}`),
          ` — ${this.t("colAccuracy")} ${pct(row.accuracy)} (${this.t("ciLabel")} ${ciRange(row.ci.accuracy)})、${this.t("inferShort")} ${fmt(row.inferMs, 1, " ms")}`,
        ),
        h("p", { class: "hint" }, why, missing > 0 ? ` ${this.t("recommendPartial", { n: missing })}` : ""),
        rec.method === this.methodId
          ? h("span", { class: "muted" }, this.t("recommendInUse"))
          : h("button", { class: "small", onclick: () => this.selectMethod(rec.method) }, this.t("recommendUse")),
      ),
    ];
  }

  private renderCompare() {
    if (!this.refs || this.datasets.length === 0) return;
    const rows = this.compareRows();
    const missing = this.methods.length - rows.length;
    const name = (id: string) => localize(this.methods.find((m) => m.id === id)?.name ?? { en: id }, this.lang);
    const controls = h("div", { class: "compare-controls" });
    if (this.compareProgress) controls.append(h("span", { class: "progress" }, this.compareProgress));
    else if (missing > 0)
      controls.append(
        h(
          "button",
          { class: "action", onclick: () => void this.compareAll() },
          rows.length === 0 ? this.t("compareRun") : this.t("compareRunMissing", { n: missing }),
        ),
      );
    if (this.searchProgress)
      controls.append(
        h("span", { class: "progress" }, this.searchProgress),
        h("button", { class: "small", onclick: () => (this.cancelSearch(), this.renderCompare()) }, this.t("searchCancel")),
      );
    else if (!this.compareProgress)
      controls.append(
        h("button", { class: "small", title: this.t("searchHint"), onclick: () => void this.searchSettings() }, this.t("searchRun")),
      );
    if (this.compareErrors.length > 0)
      controls.append(h("span", { class: "error-text" }, this.t("compareErrors", { methods: this.compareErrors.join(", ") })));
    const searched = this.searchView(name);

    if (rows.length === 0) {
      this.refs.compare.replaceChildren(controls, ...searched, h("p", { class: "muted" }, this.t("compareEmpty")));
      return;
    }
    const cols: [SortKey, MessageKey, (r: CompareRow) => string][] = [
      ["imageAuroc", "colAuroc", (r) => fmt(r.imageAuroc)],
      ["pixelAuroc", "colPixelAuroc", (r) => fmt(r.pixelAuroc)],
      ["accuracy", "colAccuracy", (r) => pct(r.accuracy)],
      ["recall", "colRecall", (r) => pct(r.recall)],
      ["fpr", "colFpr", (r) => pct(r.fpr)],
      ["meanIou", "colIou", (r) => fmt(r.meanIou)],
      ["autoThreshold", "autoThrShort", (r) => fmt(r.autoThreshold)],
      ["fitMs", "fitShort", (r) => fmt(r.fitMs, 0, " ms")],
      ["inferMs", "inferShort", (r) => fmt(r.inferMs, 1, " ms")],
    ];
    const sortBy = (key: SortKey) => {
      const lowerIsBetter = key === "fpr" || key === "fitMs" || key === "inferMs";
      const dir: SortDir =
        this.compareSort.key === key ? (this.compareSort.dir === "asc" ? "desc" : "asc") : lowerIsBetter ? "asc" : "desc";
      this.compareSort = { key, dir };
      this.renderCompare();
    };
    const arrow = (key: SortKey) => (this.compareSort.key === key ? (this.compareSort.dir === "asc" ? " ▲" : " ▼") : "");
    const ties = indistinguishableFromBest(rows, this.compareSort.key);
    const table = h(
      "table",
      { class: "compare-table" },
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          h("th", {}, this.t("method")),
          ...cols.map(([key, label]) => h("th", { class: "sortable", onclick: () => sortBy(key) }, this.t(label) + arrow(key))),
        ),
      ),
      h(
        "tbody",
        {},
        ...rows.map((r) =>
          h(
            "tr",
            {
              class: [r.method === this.methodId ? "selected" : "", ties.has(r.method) ? "tie-best" : ""].join(" ").trim(),
              title: ties.has(r.method) ? this.t("compareTieHint") : "",
              onclick: () => this.selectMethod(r.method),
            },
            h("td", {}, name(r.method)),
            ...cols.map(([key, , cell]) => {
              const ci = key === "accuracy" || key === "recall" || key === "fpr" ? r.ci[key] : null;
              return h("td", { class: "num" }, cell(r), ci ? h("span", { class: "ci" }, ciRange(ci)) : "");
            }),
          ),
        ),
      ),
    );
    // The top method is among `ties` itself: the others are what the test images cannot tell apart from it.
    const note =
      ties.size === 0
        ? h("p", { class: "hint tie-note" }, this.t("compareCiNote"))
        : h(
            "p",
            { class: "hint tie-note" },
            h("span", { class: "tie-swatch" }),
            ties.size > 1 ? this.t("compareTieNote", { n: ties.size - 1 }) : this.t("compareTieNone"),
          );
    this.refs.compare.replaceChildren(
      controls,
      ...searched,
      ...this.recommendation(rows, missing, name),
      h("div", { class: "table-wrap" }, table),
      note,
    );
  }
}

/** A file name with line-break opportunities after each "_" (ng_missing_pad_00.png wraps at a word). */
function breakAfterUnderscores(name: string): (string | HTMLElement)[] {
  return name.split(/(?<=_)/).flatMap((part, i) => (i === 0 ? [part] : [h("wbr", {}), part]));
}
