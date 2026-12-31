/**
 * The method comparison tab: running the comparison of every method and the
 * settings search, and what they found. How it looks is in compareView.ts.
 */
import { compareRow, CompareRowCache, sortRows, type CompareRow } from "../lib/compare";
import type { AnalysisOptions, AnalysisResult, Engine, MethodInfo } from "../lib/engine";
import { scaleMinArea } from "../lib/resolution";
import type { ResultStore } from "../lib/results";
import { runPool, sameSetting, searchGrid, type SettingPick, type SettingRows } from "../lib/search";
import { compareControls, compareTable, nextSort, recommendation, searchResult, settingLabel, type CompareSort } from "./compareView";
import { h } from "./dom";
import type { Tr } from "./parts";

/** What is analysed and judged on screen. */
export interface CompareContext {
  datasetPath: string;
  methodId: string;
  options: AnalysisOptions;
  minArea: number;
  allowedFpr: number;
}

/** What the panel needs from the main window. */
export interface CompareHost {
  readonly t: Tr;
  readonly engine: Pick<Engine, "analyzeAll">;
  readonly store: ResultStore;
  /** Where the panel draws; null while there is no window or no dataset. */
  body(): HTMLElement | null;
  /** Null without a dataset. */
  current(): CompareContext | null;
  methods(): MethodInfo[];
  methodName(id: string): string;
  /** Analyses the backend runs at once. */
  workers(): number;
  /** Whether the comparison tab is open and no analysis is running for the main view. */
  ready(): boolean;
  selectMethod(id: string): void;
  applySetting(pick: SettingPick): void;
  /** A comparison ended: the checks that combine methods have more to go by. */
  compared(): void;
}

interface Search {
  datasetPath: string;
  exclude: string;
  /** Conditions the rows were judged under (min area at `size`). */
  minArea: number;
  size: number;
  allowedFpr: number;
  results: SettingRows[];
  errors: string[];
}

const excludeKey = (options: AnalysisOptions) => (options.exclude ?? []).join("\u0001");

export class ComparePanel {
  /** Progress of the comparison of every method while it runs. */
  progress: string | null = null;
  /** Why a method's analysis failed in a comparison, by `ResultStore.key`: not tried again on its own. */
  private readonly failures = new Map<string, string>();
  private token = 0;
  /** The settings search: its progress while it runs, its outcome after. */
  private searchProgress: string | null = null;
  private searchToken = 0;
  private search: Search | null = null;
  private sort: CompareSort = { key: "imageAuroc", dir: "desc" };
  private readonly rowCache = new CompareRowCache();

  constructor(private readonly host: CompareHost) {}

  private get t(): Tr {
    return this.host.t;
  }

  /** The comparison row of `result` under the current min area and allowed false-positive rate. */
  row(result: AnalysisResult): CompareRow {
    const { minArea, allowedFpr } = this.host.current()!;
    return this.rowCache.get(result, minArea, allowedFpr);
  }

  /** The finished analyses of what is shown, in the methods' order. */
  results(): AnalysisResult[] {
    const now = this.host.current();
    if (!now) return [];
    return this.host.methods().flatMap((m) => this.host.store.get(m.id, now.datasetPath, now.options) ?? []);
  }

  /** The rows of the comparison table, sorted. */
  rows(): CompareRow[] {
    return sortRows(this.results().map((r) => this.row(r)), this.sort.key, this.sort.dir);
  }

  /** Stop following the running comparison (another dataset or setting). */
  cancel(): void {
    this.token++;
    this.progress = null;
  }

  cancelSearch(): void {
    this.searchToken++;
    this.searchProgress = null;
  }

  /** The files of `datasetPath` changed: drop its failures and its search. */
  forget(datasetPath: string): void {
    for (const key of [...this.failures.keys()]) if (this.host.store.isOf(key, datasetPath)) this.failures.delete(key);
    if (this.search?.datasetPath === datasetPath) this.search = null;
  }

  /** With the tab open, analyse the methods that have no figures yet for what is shown. */
  auto(): void {
    const now = this.host.current();
    if (!now || !this.host.ready() || this.progress !== null || this.searchProgress !== null) return;
    if (this.missing(now, false).length > 0) void this.compareAll(false);
  }

  /** Methods without figures for `now`; those that failed before only if `retry`. */
  private missing(now: CompareContext, retry: boolean): string[] {
    const { store } = this.host;
    return this.host
      .methods()
      .map((m) => m.id)
      .filter(
        (id) =>
          !store.get(id, now.datasetPath, now.options) &&
          (retry || !this.failures.has(store.key(id, now.datasetPath, now.options))),
      );
  }

  /** Analyse the methods without figures yet; those that failed before only if `retry`. */
  async compareAll(retry = true): Promise<void> {
    const now = this.host.current();
    if (!now) return;
    const token = ++this.token;
    const key = (id: string) => this.host.store.key(id, now.datasetPath, now.options);
    const missing = this.missing(now, retry);
    for (const id of missing) this.failures.delete(key(id));
    const out = await this.host.store.analyzeMany(
      missing,
      now.datasetPath,
      now.options,
      (done, total, running) => {
        if (token !== this.token) return;
        const methods = running.map((id) => this.host.methodName(id)).join(this.t("listSeparator"));
        this.progress = running.length ? this.t("compareProgress", { done, total, method: methods }) : null;
        this.render();
      },
      () => token !== this.token,
      this.host.workers(),
    );
    if (token !== this.token) return;
    this.progress = null;
    for (const e of out.errors) this.failures.set(key(e.method), e.error);
    this.render();
    this.host.compared();
  }

  /**
   * Every method under every resolution x preprocessing, judged with the current
   * min area (scaled to each resolution) and allowed false-positive rate. Only the
   * comparison rows are kept: whole results at every setting would not fit in memory.
   */
  private async searchSettings(): Promise<void> {
    const now = this.host.current();
    if (!now || this.searchProgress) return;
    const token = ++this.searchToken;
    const { datasetPath, minArea, allowedFpr } = now;
    const { size: fromSize, exclude } = now.options;
    const grid = searchGrid();
    const methods = this.host.methods().map((m) => m.id);
    const tasks = grid.flatMap((setting) => methods.map((method) => ({ setting, method })));
    this.searchProgress = this.t("searchProgress", { done: 0, total: tasks.length });
    this.render();
    const out = await runPool(
      tasks,
      this.host.workers(),
      async ({ setting, method }) => {
        const opts = { ...setting, exclude };
        const result =
          this.host.store.get(method, datasetPath, opts) ?? (await this.host.engine.analyzeAll(method, datasetPath, opts));
        return compareRow(result, scaleMinArea(minArea, fromSize, setting.size), allowedFpr);
      },
      (done, total) => {
        if (token !== this.searchToken) return;
        this.searchProgress = this.t("searchProgress", { done, total });
        this.render();
      },
      () => token !== this.searchToken,
    );
    if (token !== this.searchToken) return;
    this.searchProgress = null;
    this.search = {
      datasetPath,
      exclude: excludeKey(now.options),
      minArea,
      size: fromSize,
      allowedFpr,
      results: grid.map((setting) => ({
        setting,
        rows: tasks.flatMap((task, i) => (sameSetting(task.setting, setting) && out.results[i] ? [out.results[i]!] : [])),
      })),
      errors: out.errors.map((e) => `${settingLabel(this.t, e.task.setting)}${this.t("partSeparator")}${this.host.methodName(e.task.method)}`),
    };
    this.render();
  }

  /** "method (why)" for each method whose analysis failed for what is shown. */
  private errors(now: CompareContext): string[] {
    const { store } = this.host;
    return this.host.methods().flatMap((m) => {
      if (store.get(m.id, now.datasetPath, now.options)) return [];
      const error = this.failures.get(store.key(m.id, now.datasetPath, now.options));
      return error === undefined ? [] : [`${this.host.methodName(m.id)} (${error})`];
    });
  }

  /** The settings search's outcome, if it was for this dataset and these exclusions. */
  private searchView(now: CompareContext, name: (id: string) => string): HTMLElement[] {
    const s = this.search;
    if (!s || s.datasetPath !== now.datasetPath || s.exclude !== excludeKey(now.options)) return [];
    const { size, preprocess } = now.options;
    const stale = scaleMinArea(s.minArea, s.size, size) !== now.minArea || s.allowedFpr !== now.allowedFpr;
    return searchResult(
      this.t,
      { results: s.results, errors: s.errors, stale },
      { setting: { size, preprocess }, method: now.methodId },
      name,
      (pick) => this.host.applySetting(pick),
    );
  }

  render(): void {
    const body = this.host.body();
    const now = this.host.current();
    if (!body || !now) return;
    const rows = this.rows();
    const methods = this.host.methods().map((m) => m.id);
    const missing = methods.length - rows.length;
    const name = (id: string) => this.host.methodName(id);
    const select = (id: string) => this.host.selectMethod(id);
    const analysed = new Set(rows.map((r) => r.method));
    body.replaceChildren(
      compareControls(this.t, {
        compareProgress: this.progress,
        missing,
        analysed: rows.length,
        searchProgress: this.searchProgress,
        errors: this.errors(now),
        onCompare: () => void this.compareAll(),
        onSearch: () => void this.searchSettings(),
        onCancelSearch: () => (this.cancelSearch(), this.render()),
      }),
      ...this.searchView(now, name),
      ...(rows.length === 0
        ? [h("p", { class: "muted" }, this.t("compareEmpty"))]
        : recommendation(this.t, rows, missing, now.methodId, name, select)),
      ...compareTable(
        this.t,
        rows,
        this.sort,
        now.methodId,
        name,
        (key) => ((this.sort = nextSort(this.sort, key)), this.render()),
        select,
        methods.filter((id) => !analysed.has(id)),
      ),
    );
  }
}
