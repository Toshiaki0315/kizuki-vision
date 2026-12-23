/** The export section: its controls, and what goes into the exported folder. Writing it is in exportRun.ts. */
import type { CompareRow } from "../lib/compare";
import type { DatasetInfo, Engine, ExportFile, Preprocess } from "../lib/engine";
import { comparisonTable, exportFolderName, imageTable, settingsTable, toCsv } from "../lib/exporter";
import type { MessageKey } from "../lib/i18n";
import type { Session } from "../lib/session";
import { h } from "./dom";
import { failureMessage, imageFile, runExport } from "./exportRun";
import type { Tr } from "./parts";

/** localStorage key: whether the section is unfolded. */
const OPEN_KEY = "kizuki.exportOpen";

/** What to export, as shown when the export begins. */
export interface ExportSource {
  session: Session;
  dataset: DatasetInfo;
  size: number;
  preprocess: Preprocess;
  /** The comparison table's rows. */
  compared: CompareRow[];
  /** CSV files of the training-image and label checks. */
  checks: ExportFile[];
}

/** What the section needs from the main window. */
export interface ExportHost {
  readonly t: Tr;
  readonly engine: Pick<Engine, "exportCreate" | "exportWrite" | "exportDiscard" | "exportReveal">;
  readonly pickFolder: () => Promise<string | null>;
  /** Null while there is nothing to export. */
  source(): ExportSource | null;
  /** Whether there is a result to export and no analysis is running. */
  ready(): boolean;
  methodName(id: string): string;
}

interface Elements {
  run: HTMLButtonElement;
  reveal: HTMLButtonElement;
  status: HTMLElement;
}

export class ExportPanel {
  private withImages = true;
  private running = false;
  /** Last message and whether it is an error. */
  private message: { text: string; error: boolean } | null = null;
  /** Folder of the last finished export, for "Show in Finder". */
  private folder: string | null = null;
  private els: Elements | null = null;

  constructor(private readonly host: ExportHost) {}

  private get t(): Tr {
    return this.host.t;
  }

  /**
   * The controls, made anew for a new window. Folded away by default (remembered):
   * they are used now and then and would push the numbers above out of view. The
   * full description of the files is in the tooltip of the short one.
   */
  view(): HTMLElement {
    const run = h("button", { class: "action", onclick: () => void this.run() }, this.t("exportRun"));
    const reveal = h("button", { class: "small", onclick: () => void this.reveal() }, this.t("exportReveal"));
    const status = h("p", { class: "export-status" });
    this.els = { run, reveal, status };
    const images = h("input", { type: "checkbox", checked: this.withImages });
    images.addEventListener("change", () => (this.withImages = images.checked));
    const details = h(
      "details",
      { class: "export-section" },
      h("summary", {}, this.t("exportPanel")),
      h("p", { class: "hint", title: this.t("exportHint") }, this.t("exportHintShort"), h("span", { class: "info" }, " ⓘ")),
      h("label", { class: "check" }, images, " ", this.t("exportWithImages")),
      h("div", { class: "export-actions" }, run, reveal),
    );
    details.open = localStorage.getItem(OPEN_KEY) === "1";
    details.addEventListener("toggle", () => localStorage.setItem(OPEN_KEY, details.open ? "1" : "0"));
    // The status stays visible with the section folded, so a finished export is never missed.
    return h("div", {}, details, status);
  }

  /** Show the state of the export in the controls. */
  refresh(): void {
    if (!this.els) return;
    const { run, reveal, status } = this.els;
    run.disabled = this.running || !this.host.ready();
    status.hidden = this.message === null;
    status.textContent = this.message?.text ?? "";
    status.classList.toggle("error-text", this.message?.error ?? false);
    reveal.hidden = this.folder === null || this.running;
  }

  private say(text: string, error = false): void {
    this.message = { text, error };
    this.refresh();
  }

  /** Save the current results (CSV, and optionally images) into a new folder the user picks. */
  private async run(): Promise<void> {
    if (this.running) return;
    // As of now: another method or setting may be picked meanwhile.
    const source = this.host.source();
    if (!source) return;
    const { session: s, dataset, size, preprocess, compared, checks } = source;
    const methodId = s.result.fit.method;
    const methodName = (id: string) => this.host.methodName(id);
    const tr = (key: MessageKey) => this.t(key); // the tables hand it to `map`, which would add an index as `vars`
    const dir = await this.host.pickFolder();
    if (!dir) return;
    this.running = true;
    this.folder = null;
    const at = new Date();
    // Snapshot now: sliders may move while the images are written.
    const evals = s.evaluateAll();
    const scores = s.imageScores();
    const method = methodName(methodId);
    const caption = { method, threshold: s.threshold };
    const total = this.withImages ? evals.length : 0;
    const settings = { dataset: dataset.name, datasetPath: dataset.path, method, methodId, size, preprocess, session: s, exportedAt: at };
    const out = await runExport(
      this.host.engine,
      {
        dir,
        folderName: exportFolderName(dataset.name, methodId, at),
        tables: [
          { path: "images.csv", text: toCsv(imageTable(s, tr)) },
          { path: "comparison.csv", text: toCsv(comparisonTable(compared, methodName, tr)) },
          { path: "settings.csv", text: toCsv(settingsTable(settings, tr)) },
          ...checks,
        ],
        images: total,
        image: (i) => imageFile(this.t, evals[i], i, total, { ...caption, score: scores[i].score }, s.result.aspect ?? 1),
      },
      (done) => this.say(this.t("exportProgress", { done, total })),
    );
    this.folder = out.ok ? out.folder : null;
    this.running = false;
    if (out.ok) this.say(this.t("exportDone", { path: out.folder }));
    else this.say(failureMessage(this.t, out), true);
  }

  private async reveal(): Promise<void> {
    if (!this.folder) return;
    try {
      await this.host.engine.exportReveal(this.folder);
    } catch (e) {
      this.say(this.t("exportRevealFailed", { error: String(e) }), true);
    }
  }
}
