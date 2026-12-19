/** Kizuki-Vision main window: dataset/method picker, 3-view inspection, sliders, method guide. */
import type { DatasetInfo, Engine, MethodInfo } from "../lib/engine";
import { localize, t, type Lang, type MessageKey } from "../lib/i18n";
import { Session } from "../lib/session";
import { fmt, h, pct } from "./dom";
import { decodePng, drawDetected, drawHeatmap, drawInput, VIEW_SIZE } from "./draw";

const SIZE = 64;
const DEFAULT_MIN_AREA = 20;
const MAX_MIN_AREA = 200;
const PREFERRED_METHOD = "padim_lite";
const PREFERRED_DATASET = "PCB-Trace";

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
  guide: HTMLElement;
  datasetInfo: HTMLElement;
  methods: HTMLElement;
  views: { input: HTMLCanvasElement; heatmap: HTMLCanvasElement; detected: HTMLCanvasElement };
  viewTitle: HTMLElement;
  overlay: HTMLElement;
  error: HTMLElement;
}

export class App {
  private lang: Lang;
  private root = "";
  private datasets: DatasetInfo[] = [];
  private methods: MethodInfo[] = [];
  private datasetIdx = 0;
  private methodId = "";
  private imageIdx = 0;
  private session: Session | null = null;
  private minArea = DEFAULT_MIN_AREA;
  private showGt = true;
  private loading: string | null = null;
  private error: string | null = null;
  private token = 0;
  private refs!: Refs;

  constructor(
    private readonly host: HTMLElement,
    private readonly engine: Engine,
  ) {
    this.lang = localStorage.getItem("kizuki.lang") === "en" ? "en" : "ja";
  }

  private t(key: MessageKey, vars?: Record<string, string | number>) {
    return t(this.lang, key, vars);
  }

  async start(): Promise<void> {
    this.renderShell();
    try {
      this.root = await this.engine.projectRoot();
      const samples = `${this.root}/samples`;
      [this.methods, this.datasets] = await Promise.all([
        this.engine.listMethods(),
        this.engine.listDatasets(samples),
      ]);
      if (this.datasets.length === 0) throw this.t("noDatasets", { root: samples });
      this.methodId = (this.methods.find((m) => m.id === PREFERRED_METHOD) ?? this.methods[0]).id;
      this.datasetIdx = Math.max(0, this.datasets.findIndex((d) => d.name === PREFERRED_DATASET));
      this.renderShell();
      await this.analyze();
    } catch (e) {
      this.setError(e);
    }
  }

  // --- actions -----------------------------------------------------------

  private async analyze(): Promise<void> {
    const token = ++this.token;
    const method = this.methods.find((m) => m.id === this.methodId)!;
    this.loading = this.t("loadingFit", { method: localize(method.name, this.lang) });
    this.error = null;
    this.refreshStatus();
    try {
      const result = await this.engine.analyzeAll(this.methodId, this.dataset.path, SIZE);
      if (token !== this.token) return;
      this.session = new Session(result, this.minArea);
      this.imageIdx = Math.min(this.imageIdx, result.images.length - 1);
      this.loading = null;
      this.syncSliders();
      this.update();
    } catch (e) {
      if (token === this.token) this.setError(e);
    }
  }

  private setError(e: unknown) {
    this.loading = null;
    this.error = this.t("engineError", { message: String(e) });
    this.refreshStatus();
  }

  private get dataset(): DatasetInfo {
    return this.datasets[this.datasetIdx];
  }

  // --- layout ------------------------------------------------------------

  private renderShell(): void {
    const canvas = () => h("canvas", { width: VIEW_SIZE, height: VIEW_SIZE, class: "view-canvas" });
    const views = { input: canvas(), heatmap: canvas(), detected: canvas() };
    const threshold = h("input", { type: "range", min: 0, max: 1, step: 0.005, value: 0.5 });
    const minArea = h("input", { type: "range", min: 1, max: MAX_MIN_AREA, step: 1, value: this.minArea });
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
    const autoButton = h("button", { class: "link-button", onclick: () => (this.session?.useAuto(), this.syncSliders(), this.update()) }, this.t("useAuto"));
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
      guide: h("div", { class: "guide-body" }),
      datasetInfo: h("div", { class: "muted" }),
      methods: h("div", { class: "method-list", role: "radiogroup" }),
      views,
      viewTitle: h("h2", {}),
      overlay: h("div", { class: "overlay", hidden: true }),
      error: h("div", { class: "error", hidden: true }),
    };

    const datasetSelect = h("select", { "aria-label": this.t("dataset") });
    this.datasets.forEach((d, i) => datasetSelect.append(h("option", { value: i, selected: i === this.datasetIdx }, d.name)));
    datasetSelect.addEventListener("change", () => {
      this.datasetIdx = Number(datasetSelect.value);
      this.imageIdx = 0;
      this.renderDatasetInfo();
      void this.analyze();
    });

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
          this.refs.datasetInfo,
          h("h3", {}, this.t("method")),
          this.refs.methods,
          h("h3", {}, this.t("imageList")),
          this.refs.images,
        ),
        h(
          "section",
          { class: "panel center" },
          this.refs.viewTitle,
          h("div", { class: "views" }, view("input", "input"), view("heatmap", "heatmap"), view("detected", "detected")),
          h("label", { class: "check" }, gtToggle, " ", this.t("groundTruth"), h("span", { class: "legend gt" }), h("span", { class: "legend box" }), this.t("detected")),
          this.refs.overlay,
        ),
        h(
          "section",
          { class: "panel metrics-panel" },
          h("h2", {}, this.t("metricsPanel")),
          h("label", { class: "slider" }, h("span", {}, this.t("threshold")), this.refs.thresholdValue, threshold),
          h("div", { class: "auto-row", title: this.t("autoThresholdHint") }, h("span", {}, `${this.t("autoThreshold")}: `), this.refs.autoValue, autoButton),
          h("label", { class: "slider" }, h("span", {}, this.t("minArea")), this.refs.minAreaValue, minArea),
          h("hr", {}),
          this.refs.metrics,
        ),
        h("section", { class: "panel guide" }, h("h2", {}, this.t("guidePanel")), this.refs.guide),
        h("section", { class: "panel summary" }, h("h2", {}, this.t("datasetSummary")), this.refs.summary),
      ),
    );
    this.renderDatasetInfo();
    this.renderMethods();
    this.renderGuide();
    this.syncSliders();
    this.update();
    this.refreshStatus();
  }

  private toggleLang() {
    this.lang = this.lang === "ja" ? "en" : "ja";
    localStorage.setItem("kizuki.lang", this.lang);
    document.documentElement.lang = this.lang;
    this.renderShell();
  }

  private renderDatasetInfo() {
    const d = this.datasets[this.datasetIdx];
    this.refs.datasetInfo.replaceChildren(
      ...(d ? [h("div", {}, this.t("trainCount", { n: d.train_count })), h("div", {}, this.t("testCount", { n: d.test.length }))] : []),
    );
  }

  private renderMethods() {
    this.refs.methods.replaceChildren(
      ...this.methods.map((m) => {
        const input = h("input", { type: "radio", name: "method", value: m.id, checked: m.id === this.methodId });
        input.addEventListener("change", () => {
          this.methodId = m.id;
          this.renderGuide();
          void this.analyze();
        });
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
  }

  private update() {
    this.refreshStatus();
    const s = this.session;
    if (!s) return;
    const all = s.evaluateAll();
    const ev = all[this.imageIdx];
    const { width, height } = s.result.fit;

    // Image list with verdicts.
    this.refs.images.replaceChildren(
      ...all.map((e, i) => {
        const correct = e.image.expected === null ? null : e.image.expected === e.judgement.label;
        return h(
          "li",
          {},
          h(
            "button",
            { class: `image-item${i === this.imageIdx ? " selected" : ""}`, onclick: () => ((this.imageIdx = i), this.update()) },
            h("span", { class: "name" }, e.image.image),
            h("span", { class: `chip ${e.judgement.label.toLowerCase()}` }, e.judgement.label),
            correct === null ? null : h("span", { class: correct ? "mark ok" : "mark ng", title: `${this.t("expected")}: ${e.image.expected}` }, correct ? "✓" : "✗"),
          ),
        );
      }),
    );

    // Views.
    this.refs.viewTitle.replaceChildren(
      `${this.t("viewPanel")} — ${ev.image.image}`,
      ev.image.expected ? h("span", { class: "muted" }, `  (${this.t("expected")}: ${ev.image.expected})`) : "",
    );
    drawHeatmap(this.refs.views.heatmap, ev.image.anomaly_map, width, height);
    const token = this.token;
    const imageIdx = this.imageIdx;
    void decodePng(ev.image.input_png).then((input) => {
      if (token !== this.token || imageIdx !== this.imageIdx) return;
      drawInput(this.refs.views.input, input);
      drawDetected(this.refs.views.detected, input, ev.judgement.mask, ev.judgement.bboxes, this.showGt ? ev.image.gt_mask : null);
    });

    // Metrics for the selected image.
    const j = ev.judgement;
    const row = (label: string, value: Node | string, cls = "") => [h("dt", {}, label), h("dd", { class: cls }, value)];
    this.refs.metrics.replaceChildren(
      ...row(this.t("status"), j.label, `status ${j.label.toLowerCase()}`),
      ...row(this.t("expected"), ev.image.expected ?? this.t("na")),
      ...row(this.t("maxScore"), fmt(j.maxScore)),
      ...row(this.t("defectArea"), `${j.defectArea} px`),
      ...row(this.t("regions"), String(j.bboxes.length)),
      ...row(this.t("iou"), fmt(ev.iou)),
      ...row(this.t("inference"), fmt(ev.image.inference_ms, 1, " ms")),
      ...row(this.t("fitTime"), fmt(s.result.fit.fit_ms, 1, " ms")),
    );

    const sum = s.summary();
    this.refs.summary.replaceChildren(
      ...row(this.t("accuracy"), sum.accuracy === null ? this.t("na") : `${pct(sum.accuracy)} (${sum.correct}/${sum.labelled})`),
      ...row(this.t("recall"), pct(sum.recall), "good"),
      ...row(this.t("fpr"), pct(sum.fpr), "bad"),
      ...row(this.t("meanIou"), fmt(sum.meanIou)),
    );
  }
}
