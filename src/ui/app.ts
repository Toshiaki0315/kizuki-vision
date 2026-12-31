/**
 * Kizuki-Vision main window: the state, the actions and the layout. The parts it
 * draws are in setup.ts (first run), lists.ts (the left list), trainingCheck.ts
 * (the training-image check), inspectView.ts (the numbers and the normal images
 * compared with), comparePanel.ts (the comparison and the settings search),
 * exportPanel.ts (the export) and parts.ts.
 */
import { DatasetCatalog } from "../lib/datasets";
import { PREPROCESSING, type AnalysisOptions, type ExportFile, type DatasetInfo, type Engine, type MethodInfo, type Preprocess } from "../lib/engine";
import { ALLOWED_FPRS, readAllowedFpr, writeAllowedFpr } from "../lib/fpr";
import { labelConsensus, trainingConsensus, trustedMethods, typicalNormal, type LabelVotes } from "../lib/consensus";
import { readExclusions, writeExclusions } from "../lib/exclusions";
import { inspectTraining } from "../lib/inspection";
import { preprocessLabelKey, readPreprocess, writePreprocess } from "../lib/preprocess";
import { localize, t, type Lang, type MessageKey } from "../lib/i18n";
import { guideView } from "./guideView";
import { maxMinArea, readResolution, RESOLUTIONS, scaleMinArea, writeResolution } from "../lib/resolution";
import { ResultStore } from "../lib/results";
import { Session, SessionCache, type ImageEvaluation } from "../lib/session";
import type { SettingPick } from "../lib/search";
import { labelCheckTable, toCsv, trainingCheckTable } from "../lib/exporter";
import { thresholdFromX } from "../lib/histogram";
import { ComparePanel } from "./comparePanel";
import { fmt, h } from "./dom";
import { decodePng, drawDetected, drawHeatmap, drawHistogram, drawInput, HIST_PAD, VIEW_SIZE } from "./draw";
import { ExportPanel } from "./exportPanel";
import { comparedView, summaryMetrics, testMetrics } from "./inspectView";
import { labelItem, legendItem, methodList, needCompare, testItem } from "./lists";
import { appHeader, metricRow, selectField, type Tr } from "./parts";
import { setupMain, type SetupState } from "./setup";
import { TrainingCheck, trainingInputs } from "./trainingCheck";

const DEFAULT_MIN_AREA = 20;
const PREFERRED_METHOD = "padim_lite";
const PREFERRED_DATASET = "基板配線";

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
  methods: HTMLSelectElement;
  compare: HTMLElement;
  views: { input: HTMLCanvasElement; heatmap: HTMLCanvasElement; detected: HTMLCanvasElement };
  viewTitle: HTMLElement;
  /** The normal images the shown test image was compared with. */
  compared: HTMLElement;
  histogram: HTMLCanvasElement;
  histogramLegend: HTMLElement;
  overlay: HTMLElement;
  error: HTMLElement;
}

/** What the main area shows. */
type MainTab = "inspect" | "compare" | "guide";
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
  private mainTab: MainTab = "inspect";
  /** Selected row of the label check (a test image index); null selects the most doubtful. */
  private labelSel: number | null = null;
  private readonly sessionCache = new SessionCache();
  /** The training-image check (the left list's second tab). */
  private readonly training: TrainingCheck;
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
  private readonly comparison: ComparePanel;
  private readonly exporting: ExportPanel;
  /** Set while the Python environment is not ready: the setup screen is shown instead. */
  private setup: SetupState | null = null;
  /** Analyses the backend runs at once (engine processes). */
  private workers = 1;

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
    this.comparison = new ComparePanel({
      t: this.t,
      engine,
      store: this.store,
      body: () => this.refs?.compare ?? null,
      current: () =>
        this.dataset
          ? {
              datasetPath: this.dataset.path,
              methodId: this.methodId,
              options: this.options,
              minArea: this.minArea,
              allowedFpr: this.allowedFpr,
            }
          : null,
      methods: () => this.methods,
      methodName: (id) => this.methodName(id),
      workers: () => this.workers,
      ready: () => this.mainTab === "compare" && this.loading === null,
      selectMethod: (id) => this.selectMethod(id),
      applySetting: (pick) => this.applySetting(pick),
      compared: () => {
        if (this.listMode !== "test") this.update();
      },
    });
    this.exporting = new ExportPanel({
      t: this.t,
      engine,
      pickFolder,
      source: () => {
        const { session, dataset, size, preprocess } = this;
        if (!session) return null;
        return { session, dataset, size, preprocess, compared: this.comparison.rows(), checks: this.checkFiles(session) };
      },
      ready: () => this.loading === null && this.session !== null,
      methodName: (id) => this.methodName(id),
    });
    this.training = new TrainingCheck({
      t: this.t,
      engine,
      refs: () => this.refs,
      current: () => ({ datasetPath: this.datasetPath, methodId: this.methodId, options: this.options }),
      exclusions: () => this.exclusions,
      setExclusions: (names) => this.setExclusions(names),
      busy: () => this.loading !== null,
      drawToken: () => this.token,
      showing: () => this.listMode === "train",
      update: () => this.update(),
      setError: (e) => this.setError(e),
      consensus: () => this.consensusSessions(),
      needCompare: (analysed) => this.needCompare(analysed),
      partialNote: (analysed) => this.partialNote(analysed),
      methodList: (ids, of) => this.methodList(ids, of),
      listHeader: (legend, extra, columns) => this.listHeader(legend, extra, columns),
      drawScores: (selected) => this.drawScores(selected),
    });
  }

  /** Messages in the current language (a bound function, to hand to the view parts). */
  private readonly t: Tr = (key, vars) => t(this.lang, key, vars);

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
    this.loading = this.t("loadingFit", { method: this.methodName(this.methodId) });
    this.error = null;
    this.refreshStatus();
    try {
      const result = await this.store.analyze(this.methodId, this.dataset.path, this.options);
      if (token !== this.token) return;
      this.session = new Session(result, this.minArea, this.allowedFpr);
      this.imageIdx = Math.max(0, Math.min(this.imageIdx, result.images.length - 1));
      this.loading = null;
      this.renderDatasetInfo();
      this.syncSliders();
      this.update();
      // The method just analysed joins the comparison table.
      this.comparison.render();
      this.comparison.auto();
    } catch (e) {
      if (token !== this.token) return;
      // The results on screen are another method's or setting's: not under this one's name.
      this.session = null;
      this.setError(e);
      this.renderShell();
    }
  }

  private setError(e: unknown) {
    this.loading = null;
    this.error = this.t("engineError", { message: String(e) });
    this.refreshStatus();
  }

  /** Switch to a setting and method found by the search. */
  private applySetting({ setting, row }: SettingPick) {
    if (this.loading !== null) return;
    if (setting.preprocess !== this.preprocess) writePreprocess(localStorage, this.datasetPath, setting.preprocess);
    this.changeSize(setting.size);
    this.methodId = row.method;
    this.restart();
  }

  /** Another dataset, setting or method: draw the window without results and analyse. */
  private restart() {
    this.session = null;
    this.comparison.cancel();
    this.renderShell();
    void this.analyze();
  }

  private selectMethod(id: string) {
    if (id === this.methodId || this.loading !== null) return;
    this.methodId = id;
    this.renderMethods();
    this.renderGuide();
    // The comparison marks the method in use (selected row, recommendation).
    this.comparison.render();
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
    this.training.clearSelection();
    this.comparison.cancelSearch();
    this.restart();
  }

  private async openFolder() {
    const folder = await this.pickFolder();
    if (!folder) return;
    try {
      const added = await this.catalog.open(folder);
      this.notices = [];
      // Listed before, now or earlier: its files may have changed since.
      for (const e of added) this.forgetResults(e.info.path);
      this.selectDataset(added[0].info.path);
    } catch (e) {
      this.notices = [this.t("folderOpenFailed", { path: folder, error: String(e) })];
      this.renderShell();
    }
  }

  /**
   * Read the current dataset's folder again and analyse it afresh: for after
   * images were added to or removed from it while the app was open. When another
   * dataset was picked meanwhile, only what was known about this one is dropped.
   */
  private async reloadDataset(): Promise<void> {
    if (!this.dataset || this.loading !== null) return;
    const path = this.dataset.path;
    try {
      await this.catalog.refresh(path);
    } catch (e) {
      this.notices = [this.t("folderOpenFailed", { path, error: String(e) })];
      this.renderShell();
      return;
    }
    this.notices = [];
    this.forgetResults(path);
    if (this.datasetPath === path) this.selectDataset(path);
  }

  /** Drop everything known about the files of the dataset at `path`: results, training images, failures. */
  private forgetResults(path: string): void {
    this.store.forget(path);
    this.training.forget(path);
    this.comparison.forget(path);
  }

  private removeDataset() {
    this.catalog.remove(this.datasetPath);
    this.selectDataset(this.datasets[0]?.path ?? "");
  }

  // --- layout ------------------------------------------------------------

  /** Build the whole window anew: at the start, and for another language, dataset or setting. */
  private renderShell(): void {
    this.refs = this.createRefs();
    this.host.replaceChildren(
      appHeader(this.t, () => this.toggleLang()),
      this.refs.error,
      h("main", { class: "grid" }, this.sidePanel(), this.mainArea()),
    );
    this.renderDatasetInfo();
    this.renderMethods();
    this.renderGuide();
    this.syncSliders();
    this.update();
    this.comparison.render();
    this.refreshStatus();
  }

  /** The controls and the places that are filled in later. */
  private createRefs(): Refs {
    const canvas = () => h("canvas", { width: VIEW_SIZE, height: VIEW_SIZE, class: "view-canvas" });
    const views = { input: canvas(), heatmap: canvas(), detected: canvas() };
    const threshold = h("input", { type: "range", min: 0, max: 1, step: 0.005, value: 0.5 });
    const minArea = h("input", { type: "range", min: 1, max: maxMinArea(this.size), step: 1, value: this.minArea });
    threshold.addEventListener("input", () => {
      this.session?.setThreshold(Number(threshold.value));
      this.rejudge();
    });
    minArea.addEventListener("input", () => {
      this.minArea = Number(minArea.value);
      this.session?.setMinArea(this.minArea);
      this.rejudge();
    });
    // The comparison re-judges every method, so refresh it once the slider is released.
    minArea.addEventListener("change", () => this.comparison.render());
    const autoButton = h("button", { class: "link-button", onclick: () => (this.session?.useAuto(), this.rejudge()) }, this.t("useAuto"));
    const histogram = h("canvas", { class: "histogram", title: this.t("histogramClick") });
    const pick = (ev: PointerEvent) => {
      if (!this.session) return;
      const rect = histogram.getBoundingClientRect();
      const plotW = rect.width - HIST_PAD.left - HIST_PAD.right;
      this.session.setThreshold(thresholdFromX(ev.clientX - rect.left, HIST_PAD.left, plotW));
      this.rejudge();
    };
    histogram.addEventListener("pointerdown", (ev) => (histogram.setPointerCapture(ev.pointerId), pick(ev)));
    histogram.addEventListener("pointermove", (ev) => histogram.hasPointerCapture(ev.pointerId) && pick(ev));

    const methods = h("select", { "aria-label": this.t("method") });
    methods.addEventListener("change", () => this.selectMethod(methods.value));
    return {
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
      methods,
      views,
      viewTitle: h("h2", {}),
      compared: h("div", { class: "compared", hidden: true }),
      histogram,
      histogramLegend: h("div", { class: "histogram-legend" }),
      overlay: h("div", { class: "overlay", hidden: true }),
      error: h("div", { class: "error", hidden: true }),
    };
  }

  /** The left column: the dataset, how it is analysed, and the list of images. */
  private sidePanel(): HTMLElement {
    return h(
      "section",
      { class: "panel side" },
      h("h2", {}, this.t("datasetPanel")),
      h("label", { class: "field" }, h("span", {}, this.t("dataset")), this.datasetSelect()),
      this.folderButtons(),
      this.resolutionField(),
      this.preprocessField(),
      ...this.notices.map((n) => h("div", { class: "notice" }, n)),
      this.refs.datasetInfo,
      h("label", { class: "field" }, h("span", {}, this.t("method")), this.refs.methods),
      this.refs.listTabs,
      this.refs.listLegend,
      this.refs.listHead,
      this.refs.images,
    );
  }

  /** The tabs and their pages, one shown at a time; the tab stays when the window is rebuilt. */
  private mainArea(): HTMLElement {
    const tabs: [MainTab, MessageKey][] = [["inspect", "inspectTab"], ["compare", "comparePanel"], ["guide", "guidePanel"]];
    const pages: HTMLElement[] = [];
    const page = (tab: MainTab, cls: string, ...children: Node[]) => {
      const el = h("section", { class: `tab-page ${cls}`, role: "tabpanel", "data-tab": tab }, ...children);
      pages.push(el);
      return el;
    };
    const tabBar = h("div", { class: "main-tabs", role: "tablist" });
    const showTab = (tab: MainTab) => {
      this.mainTab = tab;
      for (const b of tabBar.children) {
        const active = (b as HTMLElement).dataset.tab === tab;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      }
      for (const p of pages) p.hidden = p.dataset.tab !== tab;
    };
    const openTab = (tab: MainTab) => {
      showTab(tab);
      // The chart takes its size from the page, which has none while hidden: draw it again.
      if (tab === "inspect") this.update();
      this.comparison.auto();
    };
    tabBar.append(
      ...tabs.map(([tab, label]) => h("button", { class: "main-tab", role: "tab", "data-tab": tab, onclick: () => openTab(tab) }, this.t(label))),
    );
    const area = h(
      "div",
      { class: "main" },
      tabBar,
      page("inspect", "inspect-page", ...this.inspectPage()),
      page("compare", "panel compare", h("p", { class: "hint" }, this.t("compareHint")), this.refs.compare),
      page("guide", "panel guide", this.refs.guide),
    );
    showTab(this.mainTab);
    return area;
  }

  /** The inspection tab: the views with the score chart, and the numbers with the sliders. */
  private inspectPage(): HTMLElement[] {
    const gtToggle = h("input", { type: "checkbox", checked: this.showGt });
    gtToggle.addEventListener("change", () => ((this.showGt = gtToggle.checked), this.update()));
    const view = (key: keyof Refs["views"], label: MessageKey) =>
      h("figure", { class: "view" }, this.refs.views[key], h("figcaption", {}, this.t(label)));
    return [
      h(
        "section",
        { class: "panel center" },
        this.refs.viewTitle,
        h("div", { class: "views" }, view("input", "input"), view("heatmap", "heatmap"), view("detected", "detected")),
        h("label", { class: "check" }, gtToggle, " ", this.t("groundTruth"), h("span", { class: "legend gt" }), h("span", { class: "legend box" }), this.t("detected")),
        this.refs.compared,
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
        h("label", { class: "slider" }, h("span", {}, this.t("threshold")), this.refs.thresholdValue, this.refs.threshold),
        h("div", { class: "auto-row", title: this.t("autoThresholdHint") }, h("span", {}, `${this.t("autoThreshold")}: `), this.refs.autoValue, this.refs.autoButton),
        this.allowedFprField(),
        h("label", { class: "slider" }, h("span", {}, this.t("minArea")), this.refs.minAreaValue, this.refs.minArea),
        h("hr", {}),
        this.refs.metrics,
        h("h3", {}, this.t("datasetSummary")),
        this.refs.summary,
        this.exporting.view(),
      ),
    ];
  }

  /** The bundled samples and the folders the user added, in two groups. */
  private datasetSelect(): HTMLSelectElement {
    const select = h("select", { "aria-label": this.t("dataset"), disabled: this.datasets.length === 0 });
    const current = this.dataset?.path;
    for (const [source, label] of [["samples", "groupSamples"], ["added", "groupAdded"]] as const) {
      const entries = this.catalog.entries.filter((e) => e.source === source);
      if (entries.length === 0) continue;
      select.append(
        h("optgroup", { label: this.t(label) },
          ...entries.map((e) => h("option", { value: e.info.path, selected: e.info.path === current, title: e.info.path }, e.info.name)),
        ),
      );
    }
    select.addEventListener("change", () => this.selectDataset(select.value));
    return select;
  }

  /** "Open folder…", and "Remove from list" for a folder the user added. */
  private folderButtons(): HTMLElement {
    const current = this.dataset?.path;
    const isAdded = this.catalog.entries.some((e) => e.info.path === current && e.source === "added");
    return h(
      "div",
      { class: "folder-buttons" },
      h("button", { class: "small", onclick: () => void this.openFolder() }, this.t("openFolder")),
      current ? h("button", { class: "small", title: this.t("reloadHint"), onclick: () => void this.reloadDataset() }, this.t("reloadDataset")) : null,
      isAdded ? h("button", { class: "small", onclick: () => this.removeDataset() }, this.t("removeFolder")) : null,
    );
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
    this.host.replaceChildren(
      appHeader(this.t, () => this.toggleLang()),
      setupMain(this.t, this.setup!, () => void this.recheckSetup()),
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
            ...(d.unmatched_masks?.length ? [this.unmatchedMasks(d.unmatched_masks)] : []),
          ]
        : [h("div", { class: "notice" }, this.t("noDatasetsHint"))]),
    );
  }

  /** Masks that are not used, because no test image has their name: the first few by name. */
  private unmatchedMasks(names: string[]): HTMLElement {
    const shown = names.slice(0, 3).join(", ") + (names.length > 3 ? ", …" : "");
    return h("div", { class: "notice", title: names.join("\n") }, this.t("unmatchedMasks", { n: names.length, names: shown }));
  }

  private resolutionField(): HTMLElement {
    const options = RESOLUTIONS.map((size) => ({ value: size, label: `${size} px`, selected: size === this.size }));
    return selectField(this.t("resolution"), this.t("resolutionHint"), options, (v) => this.setResolution(Number(v)), {
      disabled: this.datasets.length === 0,
    });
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
    this.comparison.cancel();
    this.comparison.render();
    void this.analyze();
  }

  /** "N training images left out [put all back]", shown above either list. */
  private exclusionNote(): HTMLElement[] {
    const n = this.session?.result.fit.excluded.length ?? 0;
    if (n === 0) return [];
    return [
      h(
        "span",
        { class: "exclusion-note" },
        this.t("trainExcludedNote", { n }),
        h("button", { class: "link", onclick: () => this.setExclusions([]) }, this.t("trainRestoreAll")),
      ),
    ];
  }

  private preprocessField(): HTMLElement {
    const options = PREPROCESSING.map((p) => ({ value: p, label: this.t(preprocessLabelKey(p)), selected: p === this.preprocess }));
    return selectField(this.t("preprocess"), this.t("preprocessHint"), options, (v) => this.setPreprocess(v as Preprocess), {
      disabled: this.datasets.length === 0,
    });
  }

  private setPreprocess(p: Preprocess) {
    if (p === this.preprocess) return;
    writePreprocess(localStorage, this.datasetPath, p);
    this.restart();
  }

  private allowedFprField(): HTMLElement {
    const options = ALLOWED_FPRS.map((rate) => ({
      value: rate,
      label: rate === 0 ? this.t("allowedFprZero") : `${Math.round(rate * 100)}%`,
      selected: rate === this.allowedFpr,
    }));
    const pick = (value: string) => {
      this.allowedFpr = Number(value);
      writeAllowedFpr(localStorage, this.allowedFpr);
      this.session?.setAllowedFpr(this.allowedFpr);
      this.rejudge();
      this.comparison.render();
    };
    return selectField(this.t("allowedFpr"), this.t("allowedFprHint"), options, pick, { cls: "field inline" });
  }

  private setResolution(size: number) {
    if (size === this.size) return;
    this.changeSize(size);
    this.restart();
  }

  /** Use another resolution, the min area scaled to keep its real size. */
  private changeSize(size: number) {
    if (size === this.size) return;
    this.minArea = scaleMinArea(this.minArea, this.size, size);
    this.size = size;
    writeResolution(localStorage, size);
  }

  private renderMethods() {
    // One method is in use at a time: a drop-down list, like the dataset's.
    this.refs.methods.replaceChildren(
      ...this.methods.map((m) => h("option", { value: m.id, selected: m.id === this.methodId }, localize(m.name, this.lang))),
    );
    this.refs.methods.value = this.methodId;
  }

  private renderGuide() {
    this.refs.guide.replaceChildren(...guideView(this.t, this.lang, this.methods, this.methodId));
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
    this.refs.histogramLegend.replaceChildren(
      legendItem("normal", this.t("histogramNormal", { n: normal.length })),
      legendItem("defect", this.t("histogramDefect", { n: defect.length })),
      legendItem("threshold", this.t("histogramThreshold")),
      legendItem("auto", this.t("histogramAuto")),
      legendItem("selected", this.t("histogramSelected")),
    );
  }

  /** The threshold or min area changed: judge every image again. */
  private rejudge() {
    this.syncSliders();
    this.update();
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
    r.methods.disabled = this.loading !== null || this.methods.length === 0;
    this.exporting.refresh();
  }

  private update() {
    this.refreshStatus();
    this.renderListTabs();
    const s = this.session;
    // Only a test image has normal images to show. Do not hide them for one even for a moment: drawing the
    // chart lays the page out, and a page that is shorter just then scrolls back to its top.
    if (!s || this.listMode === "train") this.refs.compared.hidden = true;
    if (!s) return;
    this.refs.summary.replaceChildren(...summaryMetrics(this.t, s, (id) => this.methodName(id)));
    if (this.listMode === "train") this.training.render(s);
    else if (this.listMode === "labels") this.updateLabels(s);
    else this.updateTest(s);
  }

  private methodName(id: string): string {
    return localize(this.methods.find((m) => m.id === id)?.name ?? { en: id }, this.lang);
  }

  /** "a, b (2/3)" with the methods' names. */
  private methodList(ids: string[], of: number): string {
    return methodList(this.t, ids, of, (id) => this.methodName(id));
  }

  /**
   * Auto-threshold sessions of the analysed methods that tell defects apart well
   * (see `trustedMethods`), for the checks that combine methods.
   */
  private consensusSessions(): { analysed: number; trusted: Session[] } {
    const results = this.comparison.results();
    const good = new Set(trustedMethods(results.map((r) => this.comparison.row(r))));
    const trusted = results
      .filter((r) => good.has(r.fit.method))
      .map((r) => this.sessionCache.get(r, this.minArea, this.allowedFpr));
    return { analysed: results.length, trusted };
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
  private checkFiles(s: Session): ExportFile[] {
    const methodName = (id: string) => this.methodName(id);
    const tr = (key: MessageKey) => this.t(key);
    const files: ExportFile[] = [];
    const { analysed, trusted } = this.consensusSessions();
    const names = s.result.fit.train_names;
    if (names) {
      const rows = inspectTraining(names, s.calibrationScores(), { names: s.result.fit.excluded, scores: s.excludedScores() });
      const votes = analysed >= 2 ? trainingConsensus(trainingInputs(trusted)) : null;
      files.push({ path: "training_check.csv", text: toCsv(trainingCheckTable(rows, votes, methodName, tr)) });
    }
    if (analysed >= 2) {
      const votes = labelConsensus(this.labelInputs(trusted));
      if (votes.length > 0) files.push({ path: "label_check.csv", text: toCsv(labelCheckTable(votes, methodName, tr)) });
    }
    return files;
  }

  /** The ask to compare every method, or the note above a partial tally. */
  private needCompare(analysed: number): HTMLElement {
    return needCompare(this.t, analysed, this.methods.length, this.comparison.progress, () => void this.comparison.compareAll());
  }

  /** The partial-tally note to put above a check's rows, if some methods are not analysed yet. */
  private partialNote(analysed: number): HTMLElement[] {
    return analysed < this.methods.length ? [this.needCompare(analysed)] : [];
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
    if (mode === "train") this.training.open();
    if (mode === "labels") this.labelSel = null;
    this.update();
  }

  /** The list's legend line and its three column headings. */
  private listHeader(legend: Node | string, extra: Node[], columns: [MessageKey, MessageKey, MessageKey]) {
    this.refs.listLegend.replaceChildren(...extra, legend, ...this.exclusionNote());
    this.refs.listHead.replaceChildren(...columns.map((k) => h("span", {}, this.t(k))));
  }

  private updateTest(s: Session) {
    this.listHeader(this.t("listLegend"), [], ["imageHeader", "verdictHeader", "outcomeHeader"]);
    const all = s.evaluateAll();
    if (all.length === 0) {
      this.refs.images.replaceChildren(h("li", { class: "muted" }, this.t("testNone")));
      this.renderNoTestView();
      return;
    }
    this.refs.images.replaceChildren(
      ...all.map((e, i) => h("li", {}, testItem(this.t, e, i === this.imageIdx, () => ((this.imageIdx = i), this.update())))),
    );
    this.renderTestView(s, all[this.imageIdx]);
  }

  /** The centre and metrics of a dataset without test images: nothing to show. */
  private renderNoTestView() {
    this.refs.compared.hidden = true;
    this.refs.viewTitle.replaceChildren(this.t("viewPanel"));
    for (const canvas of Object.values(this.refs.views)) canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    this.drawScores(-1);
    this.refs.metrics.replaceChildren();
  }

  /** The three views and the metrics of test image `ev` (plus `extra` metric rows on top). */
  private renderTestView(s: Session, ev: ImageEvaluation, extra: Node[] = []) {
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

    const compared = comparedView(this.t, s, ev);
    this.refs.compared.hidden = compared.length === 0;
    this.refs.compared.replaceChildren(...compared);
    this.refs.metrics.replaceChildren(...extra, ...testMetrics(this.t, s, ev));
  }

  /** Labelled test images ranked by how many trusted methods judge them against their label. */
  private updateLabels(s: Session) {
    this.listHeader(this.t("labelLegend"), [], ["imageHeader", "labelHeader", "consensusVotesHeader"]);
    const all = s.evaluateAll();
    const { analysed, trusted } = this.consensusSessions();
    let votes: LabelVotes[] = [];
    if (analysed >= 2) {
      votes = labelConsensus(this.labelInputs(trusted)).filter(
        (v) => v.index < all.length && all[v.index].image.image === v.image,
      );
    }
    if (votes.length === 0) {
      const none = all.length === 0 ? "testNone" : "labelNone";
      this.refs.images.replaceChildren(analysed >= 2 || all.length === 0 ? h("li", { class: "muted" }, this.t(none)) : this.needCompare(analysed));
      if (all.length === 0) this.renderNoTestView();
      else this.renderTestView(s, all[this.imageIdx]);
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
          labelItem(this.t, v, this.methodList(v.against, v.voters), v.index === this.labelSel, () => ((this.labelSel = v.index), this.update())),
        ),
      ),
    );
    const v = votes.find((x) => x.index === this.labelSel)!;
    this.renderTestView(s, all[v.index], [
      ...metricRow(this.t("labelAgainst"), this.methodList(v.against, v.voters), v.suspicious ? "bad" : ""),
      ...(v.suspicious ? metricRow(this.t("labelReason"), this.t(v.expected === "NG" ? "labelReasonNg" : "labelReasonOk")) : []),
    ]);
  }
}
