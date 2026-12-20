/** Cache of engine analyses, shared by the main view and the comparison panel. */
import type { AnalysisResult, Engine } from "./engine";

export interface BatchOutcome {
  results: AnalysisResult[];
  errors: { method: string; error: string }[];
  cancelled: boolean;
}

export class ResultStore {
  private readonly done = new Map<string, AnalysisResult>();
  private readonly pending = new Map<string, Promise<AnalysisResult>>();

  constructor(private readonly engine: Pick<Engine, "analyzeAll">) {}

  private key(method: string, dataset: string, size: number) {
    return `${dataset}\u0000${method}\u0000${size}`;
  }

  get(method: string, dataset: string, size: number): AnalysisResult | undefined {
    return this.done.get(this.key(method, dataset, size));
  }

  analyze(method: string, dataset: string, size: number): Promise<AnalysisResult> {
    const key = this.key(method, dataset, size);
    const hit = this.done.get(key);
    if (hit) return Promise.resolve(hit);
    let p = this.pending.get(key);
    if (!p) {
      p = this.engine.analyzeAll(method, dataset, size).then(
        (r) => (this.pending.delete(key), this.done.set(key, r), r),
        (e) => {
          this.pending.delete(key);
          throw e;
        },
      );
      this.pending.set(key, p);
    }
    return p;
  }

  /**
   * Analyze `methods` one after another (the engine is a single process anyway).
   * `onProgress(done, total, nextMethod)` runs before each method and once at the end
   * with an empty name; `isCancelled` is checked before each method.
   */
  async analyzeMany(
    methods: string[],
    dataset: string,
    size: number,
    onProgress: (done: number, total: number, method: string) => void = () => {},
    isCancelled: () => boolean = () => false,
  ): Promise<BatchOutcome> {
    const out: BatchOutcome = { results: [], errors: [], cancelled: false };
    for (const [i, method] of methods.entries()) {
      if (isCancelled()) return { ...out, cancelled: true };
      onProgress(i, methods.length, method);
      try {
        out.results.push(await this.analyze(method, dataset, size));
      } catch (e) {
        out.errors.push({ method, error: String(e) });
      }
    }
    onProgress(methods.length, methods.length, "");
    return out;
  }
}
