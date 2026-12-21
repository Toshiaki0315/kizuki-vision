/** Cache of engine analyses, shared by the main view and the comparison panel. */
import type { AnalysisOptions, AnalysisResult, Engine } from "./engine";

export interface BatchOutcome {
  results: AnalysisResult[];
  errors: { method: string; error: string }[];
  cancelled: boolean;
}

export class ResultStore {
  private readonly done = new Map<string, AnalysisResult>();
  private readonly pending = new Map<string, Promise<AnalysisResult>>();

  constructor(private readonly engine: Pick<Engine, "analyzeAll">) {}

  /** Names one analysis: a method on a dataset with given options. */
  key(method: string, dataset: string, opts: AnalysisOptions) {
    const exclude = (opts.exclude ?? []).join("\u0001");
    return `${dataset}\u0000${method}\u0000${opts.size}\u0000${opts.preprocess}\u0000${exclude}`;
  }

  /** Whether `key` names an analysis of `dataset`. */
  isOf(key: string, dataset: string): boolean {
    return key.startsWith(`${dataset}\u0000`);
  }

  get(method: string, dataset: string, opts: AnalysisOptions): AnalysisResult | undefined {
    return this.done.get(this.key(method, dataset, opts));
  }

  analyze(method: string, dataset: string, opts: AnalysisOptions): Promise<AnalysisResult> {
    const key = this.key(method, dataset, opts);
    const hit = this.done.get(key);
    if (hit) return Promise.resolve(hit);
    let p = this.pending.get(key);
    if (!p) {
      // `forget` takes a running request out of `pending`: its result is then not kept.
      const current = (): boolean => this.pending.get(key) === request;
      const request: Promise<AnalysisResult> = this.engine.analyzeAll(method, dataset, { ...opts }).then(
        (r) => {
          if (current()) (this.pending.delete(key), this.done.set(key, r));
          return r;
        },
        (e) => {
          if (current()) this.pending.delete(key);
          throw e;
        },
      );
      this.pending.set(key, (p = request));
    }
    return p;
  }

  /**
   * Drop every analysis of `dataset`: its files changed, so the engine has to
   * look again. One still running is not kept when it arrives.
   */
  forget(dataset: string): void {
    for (const key of [...this.done.keys()]) if (this.isOf(key, dataset)) this.done.delete(key);
    for (const key of [...this.pending.keys()]) if (this.isOf(key, dataset)) this.pending.delete(key);
  }

  /**
   * Analyze `methods`, keeping up to `concurrency` of them running (the backend runs
   * that many engine processes). `onProgress(done, total, running)` runs whenever the
   * set of running methods changes and once at the end with none running.
   * `isCancelled` is checked before each start; running analyses are awaited.
   * Results keep the order of `methods`.
   */
  analyzeMany(
    methods: string[],
    dataset: string,
    opts: AnalysisOptions,
    onProgress: (done: number, total: number, running: string[]) => void = () => {},
    isCancelled: () => boolean = () => false,
    concurrency = 1,
  ): Promise<BatchOutcome> {
    const results: (AnalysisResult | undefined)[] = new Array(methods.length);
    const errors: BatchOutcome["errors"] = [];
    const running = new Set<number>();
    let next = 0;
    let done = 0;
    let cancelled = false;
    const report = () =>
      onProgress(
        done,
        methods.length,
        [...running].sort((a, b) => a - b).map((i) => methods[i]),
      );

    return new Promise((resolve) => {
      const pump = () => {
        while (!cancelled && running.size < Math.max(1, concurrency) && next < methods.length) {
          if (isCancelled()) {
            cancelled = true;
            break;
          }
          const i = next++;
          running.add(i);
          this.analyze(methods[i], dataset, opts)
            .then(
              (r) => void (results[i] = r),
              (e) => void errors.push({ method: methods[i], error: String(e) }),
            )
            .finally(() => {
              running.delete(i);
              done++;
              pump();
            });
        }
        report();
        if (running.size === 0) {
          resolve({ results: results.filter((r): r is AnalysisResult => r !== undefined), errors, cancelled });
        }
      };
      pump();
    });
  }
}
