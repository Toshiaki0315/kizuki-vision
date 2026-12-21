/**
 * The training-image check of the main window: the training images ranked by
 * their held-out score (by the current method or by all trusted methods), the
 * selected image's map and facts, and the exact "auto threshold without it" fit.
 */
import { trainingConsensus, type TrainingVotes } from "../lib/consensus";
import type { AnalysisOptions, Engine, FitResult, TrainImage } from "../lib/engine";
import { toggled } from "../lib/exclusions";
import type { MessageKey } from "../lib/i18n";
import { inspectTraining, upperFence, type TrainingRow } from "../lib/inspection";
import type { Session } from "../lib/session";
import { fmt, h } from "./dom";
import { decodePng, drawDetected, drawHeatmap, drawHistogram, drawInput } from "./draw";
import { legendItem, trainingItem, votesItem } from "./lists";
import { metricRow, type Tr } from "./parts";

/** The parts of the window the check draws into. */
export interface TrainingRefs {
  images: HTMLElement;
  metrics: HTMLElement;
  viewTitle: HTMLElement;
  views: { input: HTMLCanvasElement; heatmap: HTMLCanvasElement; detected: HTMLCanvasElement };
  histogram: HTMLCanvasElement;
  histogramHint: HTMLElement;
  histogramLegend: HTMLElement;
}

/** What the check needs from the main window. */
export interface TrainingHost {
  readonly t: Tr;
  readonly engine: Pick<Engine, "trainImages" | "fit">;
  refs(): TrainingRefs;
  /** The analysis on screen: its dataset, method and options. */
  current(): { datasetPath: string; methodId: string; options: AnalysisOptions };
  /** Training images left out of the current dataset. */
  exclusions(): string[];
  setExclusions(names: string[]): void;
  /** Whether an analysis is running (the exclude button waits for it). */
  busy(): boolean;
  /** Changes whenever the views are redrawn for something else. */
  drawToken(): number;
  /** Whether the check is the list on screen. */
  showing(): boolean;
  update(): void;
  setError(e: unknown): void;
  /** Sessions of the analysed methods that tell defects apart well. */
  consensus(): { analysed: number; trusted: Session[] };
  needCompare(analysed: number): HTMLElement;
  partialNote(analysed: number): HTMLElement[];
  methodList(ids: string[], of: number): string;
  /** The list's legend line (with `extra` before it) and its three column headings. */
  listHeader(legend: string, extra: Node[], columns: [MessageKey, MessageKey, MessageKey]): void;
  /** The test images' score chart (while the training images are loading). */
  drawScores(selected: number): void;
}

/** The trusted sessions' training scores, for `trainingConsensus`. */
export function trainingInputs(trusted: Session[]) {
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

/** A what-if fit that is running (an object of its own, to tell one run from the next). */
class Pending {
  readonly pending = true; // keeps the type apart from a FitResult
}

export class TrainingCheck {
  /** Ranks by the current method or by all analysed (trusted) methods. */
  private scope: "method" | "all" = "method";
  /** Selected training image by name; null selects the highest-scoring one. */
  private selected: string | null = null;
  /** Training images of the current dataset and options, fetched when the check is opened. */
  private images: { key: string; images: TrainImage[] } | null = null;
  /** Running requests for training images by options key; one taken out (`forget`) is ignored when it arrives. */
  private readonly loading = new Map<string, object>();
  /** Options key whose training images failed to load: not retried until the tab is opened again. */
  private failed: string | null = null;
  /** Exact what-if fits: the current fit with one more training image left out. */
  private readonly whatIf = new Map<string, FitResult | Pending | "error">();

  constructor(private readonly host: TrainingHost) {}

  private get t(): Tr {
    return this.host.t;
  }

  /** Start again at the most suspicious image (and try the images again after a failure). */
  open(): void {
    this.selected = null;
    this.failed = null;
  }

  /** Forget the selected image (another dataset). */
  clearSelection(): void {
    this.selected = null;
  }

  /** The files of `datasetPath` changed: drop its training images and what-if fits, running ones too. */
  forget(datasetPath: string): void {
    const own = (key: string | undefined | null) => key?.startsWith(`${datasetPath}|`) ?? false;
    if (own(this.images?.key)) this.images = null;
    if (own(this.failed)) this.failed = null;
    for (const key of [...this.loading.keys()]) if (own(key)) this.loading.delete(key);
    for (const key of [...this.whatIf.keys()]) if (JSON.parse(key)[0] === datasetPath) this.whatIf.delete(key);
  }

  private get key(): string {
    const { datasetPath, options } = this.host.current();
    return `${datasetPath}|${options.size}|${options.preprocess}`;
  }

  /** Fetch the training images for the check (once per dataset and options). */
  private async load(): Promise<void> {
    const key = this.key;
    if (this.images?.key === key || this.loading.has(key) || this.failed === key) return;
    const request = {};
    this.loading.set(key, request);
    const current = () => this.loading.get(key) === request;
    try {
      const { datasetPath, options } = this.host.current();
      const images = await this.host.engine.trainImages(datasetPath, options);
      if (current() && this.key === key) this.images = { key, images };
    } catch (e) {
      if (!current()) return;
      // Redrawing would ask again at once, and again: remember the failure instead.
      this.failed = key;
      if (this.key === key) this.host.setError(e);
    } finally {
      if (current()) this.loading.delete(key);
    }
    this.host.update();
  }

  /** The training images ranked by their held-out score, with outliers to look at. */
  render(s: Session): void {
    const fit = s.result.fit;
    const refs = this.host.refs();
    const imgs = this.images?.key === this.key ? this.images.images : null;
    const all = this.scope === "all";
    const scopeButton = (scope: "method" | "all", label: MessageKey) =>
      h(
        "button",
        {
          class: `scope${this.scope === scope ? " active" : ""}`,
          "aria-pressed": this.scope === scope ? "true" : "false",
          onclick: () => ((this.scope = scope), (this.selected = null), this.host.update()),
        },
        this.t(label),
      );
    const consensus = all ? this.host.consensus() : null;
    this.host.listHeader(
      this.t(all ? "trainLegendAll" : "trainLegend") + (fit.calibration.strategy === "in_sample" ? ` ${this.t("trainInSample")}` : ""),
      [h("span", { class: "scope-switch" }, scopeButton("method", "trainScopeMethod"), scopeButton("all", "trainScopeAll"))],
      ["imageHeader", all ? "consensusVotesHeader" : "trainScoreHeader", "trainCheckHeader"],
    );
    const byName = new Map((imgs ?? []).map((im) => [im.image, im]));
    // An older engine sends no names: then the maps follow the training images' order.
    const names = fit.train_names ?? (imgs && imgs.length === s.trainingCount ? imgs.map((im) => im.image) : null);
    if (!imgs || !names || ![...names, ...fit.excluded].every((n) => byName.has(n))) {
      this.host.drawScores(-1);
      const failed = this.failed === this.key;
      refs.images.replaceChildren(h("li", { class: "muted" }, this.t(failed ? "trainLoadFailed" : "trainLoading")));
      void this.load();
      return;
    }
    const scores = s.calibrationScores();
    const rows = inspectTraining(names, scores, { names: fit.excluded, scores: s.excludedScores() });
    const fence = upperFence(scores);
    let votes: TrainingVotes[] | null = null;
    if (consensus && consensus.analysed >= 2) {
      votes = trainingConsensus(trainingInputs(consensus.trusted)).filter((v) => byName.has(v.image));
    }
    const order = votes ? votes.map((v) => v.image) : rows.map((r) => r.image);
    const sel = order.includes(this.selected ?? "") ? this.selected! : order[0];
    // While all methods are still to be compared, keep "none chosen" so the top row is picked afterwards.
    if (!consensus || votes) this.selected = sel;
    const row = rows.find((r) => r.image === sel)!;
    this.drawScores(s, scores, fence, row);
    const select = (image: string) => () => ((this.selected = image), this.host.update());
    if (consensus && !votes) refs.images.replaceChildren(this.host.needCompare(consensus.analysed));
    else if (votes && consensus)
      refs.images.replaceChildren(
        ...this.host.partialNote(consensus.analysed),
        ...votes.map((v) =>
          h("li", {}, votesItem(this.t, v, this.host.methodList(v.flaggedBy, v.voters), v.image === this.selected, select(v.image))),
        ),
      );
    else
      refs.images.replaceChildren(
        ...rows.map((r) => h("li", {}, trainingItem(this.t, r, s.threshold, r.image === this.selected, select(r.image)))),
      );
    const vote = votes?.find((v) => v.image === row.image) ?? null;
    this.renderView(s, row, byName.get(row.image)!, sel);
    this.renderMetrics(s, row, fence, vote);
  }

  /** The score chart while checking the training images: their held-out scores and the outlier line. */
  private drawScores(s: Session, scores: number[], fence: number | null, selected: TrainingRow) {
    const refs = this.host.refs();
    const excluded = s.excludedScores();
    refs.histogramHint.textContent = this.t("trainHistogramHint");
    drawHistogram(refs.histogram, {
      normal: scores,
      defect: excluded,
      threshold: s.threshold,
      auto: s.autoThreshold(),
      selected: selected.score,
      fence,
    });
    refs.histogramLegend.replaceChildren(
      legendItem("normal", this.t("trainHistogramKept", { n: scores.length })),
      ...(excluded.length > 0 ? [legendItem("defect", this.t("trainHistogramExcluded", { n: excluded.length }))] : []),
      ...(fence !== null ? [legendItem("fence", this.t("trainFence"))] : []),
      legendItem("threshold", this.t("histogramThreshold")),
      legendItem("auto", this.t("histogramAuto")),
      legendItem("selected", this.t("histogramSelected")),
    );
  }

  /** The training image `row` in the views: its held-out map and what the current threshold finds. */
  private renderView(s: Session, row: TrainingRow, img: TrainImage, sel: string) {
    const refs = this.host.refs();
    const map = s.trainingMap(row.index, row.excluded);
    const j = s.judgeTraining(row.index, row.excluded);
    refs.viewTitle.replaceChildren(
      `${this.t("trainCheck")} — ${img.image}`,
      h("span", { class: "muted" }, `  ${this.t(row.excluded ? "trainViewNoteExcluded" : "trainViewNote")}`),
    );
    const aspect = s.result.aspect ?? 1;
    drawHeatmap(refs.views.heatmap, map.data, map.width, map.height, aspect);
    const token = this.host.drawToken();
    void decodePng(img.input_png).then((input) => {
      if (token !== this.host.drawToken() || !this.host.showing() || sel !== (this.selected ?? sel)) return;
      drawInput(refs.views.input, input, aspect);
      drawDetected(refs.views.detected, input, j.mask, j.bboxes, null, aspect);
    });
  }

  /** The facts about training image `row`, and the button that leaves it out (or puts it back). */
  private renderMetrics(s: Session, row: TrainingRow, fence: number | null, vote: TrainingVotes | null) {
    const j = s.judgeTraining(row.index, row.excluded);
    const exclusions = s.result.fit.excluded;
    const toggle = h(
      "button",
      {
        class: "action exclude-toggle",
        disabled: this.host.busy() || (!row.excluded && s.trainingCount <= 1),
        onclick: () => this.host.setExclusions(toggled(exclusions, row.image)),
      },
      this.t(row.excluded ? "trainRestore" : "trainExclude"),
    );
    const setsAuto = s.setsAutoThreshold(row.index);
    const facts = row.excluded
      ? [...metricRow(this.t("trainState"), this.t("trainExcludedState"), "muted"), ...metricRow(this.t("trainScoreHeader"), fmt(row.score))]
      : [
          ...metricRow(this.t("trainRank"), `${row.rank} / ${s.trainingCount}`),
          ...metricRow(this.t("trainScoreHeader"), fmt(row.score), row.outlier ? "bad" : ""),
          ...metricRow(this.t("trainFence"), fmt(fence)),
          h("dt", { title: this.t("trainSetsAutoHint") }, this.t("trainSetsAuto")),
          h("dd", { class: setsAuto ? "bad" : "" }, this.t(setsAuto ? "yes" : "no")),
          h("dt", { title: this.t("trainWithoutHint") }, this.t("trainWithout")),
          h("dd", { class: "nowrap" }, this.whatIfValue(s, row.image)),
        ];
    this.host.refs().metrics.replaceChildren(
      ...(vote ? metricRow(this.t("consensusFlaggedBy"), this.host.methodList(vote.flaggedBy, vote.voters), vote.suspicious ? "bad" : "") : []),
      ...metricRow(this.t("status"), j.label, `status ${j.label.toLowerCase()}`),
      ...facts,
      ...metricRow(this.t("maxScore"), fmt(j.maxScore)),
      ...metricRow(this.t("defectArea"), `${j.defectArea} px`),
      h("dd", { class: "full" }, toggle),
    );
  }

  private whatIfKey(image: string): string {
    const { datasetPath, methodId, options } = this.host.current();
    return JSON.stringify([datasetPath, methodId, options, image]);
  }

  /** "a → b" once the exact what-if fit is in, else a button that starts it. */
  private whatIfValue(s: Session, image: string): Node {
    const got = this.whatIf.get(this.whatIfKey(image));
    if (got instanceof Pending) return h("span", { class: "muted" }, this.t("trainWithoutRunning"));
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
    const { datasetPath, methodId, options } = this.host.current();
    const opts = { ...options, exclude: toggled(this.host.exclusions(), image) };
    const run = new Pending();
    this.whatIf.set(key, run);
    this.host.update();
    let outcome: FitResult | "error";
    try {
      outcome = await this.host.engine.fit(methodId, datasetPath, opts);
    } catch (e) {
      outcome = "error";
      console.error(e);
    }
    if (this.whatIf.get(key) !== run) return; // the files changed meanwhile
    this.whatIf.set(key, outcome);
    this.host.update();
  }
}
