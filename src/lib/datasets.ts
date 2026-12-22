/** Datasets shown in the GUI: the bundled samples plus folders the user opened (remembered). */
import type { DatasetInfo, Engine } from "./engine";

const KEY = "kizuki.folders";

type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void };

export interface DatasetEntry {
  info: DatasetInfo;
  source: "samples" | "added";
  /** The folders the user opened that hold it (the dataset itself, its parent, or both); none for samples. */
  folders: string[];
}

export function readSavedFolders(storage: Pick<Store, "getItem">): string[] {
  try {
    const v: unknown = JSON.parse(storage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function writeSavedFolders(storage: Pick<Store, "setItem">, paths: string[]): void {
  storage.setItem(KEY, JSON.stringify(paths));
}

export function addPaths(saved: string[], paths: string[]): string[] {
  return [...new Set([...saved, ...paths])];
}

export class DatasetCatalog {
  entries: DatasetEntry[] = [];

  constructor(
    private readonly engine: Pick<Engine, "listDatasets" | "openFolder">,
    private readonly storage: Store,
  ) {}

  /** Load samples and every remembered folder; returns the folders that failed to open. */
  async load(samplesRoot: string): Promise<{ path: string; error: string }[]> {
    const samples = await this.engine.listDatasets(samplesRoot).catch(() => [] as DatasetInfo[]);
    this.entries = samples.map((info) => ({ info, source: "samples", folders: [] }));
    const failed: { path: string; error: string }[] = [];
    for (const folder of readSavedFolders(this.storage)) {
      try {
        this.add(folder, await this.engine.openFolder(folder));
      } catch (e) {
        failed.push({ path: folder, error: String(e) });
      }
    }
    return failed;
  }

  /** Open a folder (a dataset or a folder of datasets), remember it, return its entries. */
  async open(folder: string): Promise<DatasetEntry[]> {
    const found = await this.engine.openFolder(folder);
    const added = this.add(folder, found);
    writeSavedFolders(this.storage, addPaths(readSavedFolders(this.storage), [folder]));
    return added;
  }

  /**
   * Forget every opened folder that holds the dataset at `datasetPath`, so it
   * does not come back at the next start. Datasets left without a folder go too.
   */
  remove(datasetPath: string): void {
    const entry = this.entries.find((e) => e.info.path === datasetPath);
    if (!entry || entry.source === "samples") return;
    const gone = new Set(entry.folders);
    for (const e of this.entries) e.folders = e.folders.filter((f) => !gone.has(f));
    this.entries = this.entries.filter((e) => e.source === "samples" || e.folders.length > 0);
    writeSavedFolders(this.storage, readSavedFolders(this.storage).filter((p) => !gone.has(p)));
  }

  /**
   * Ask the engine about the dataset at `datasetPath` again (images were added
   * or removed) and keep the answer in its entry. Rejects, changing nothing,
   * when it is not listed or no longer a dataset.
   */
  async refresh(datasetPath: string): Promise<DatasetInfo> {
    const entry = this.entries.find((e) => e.info.path === datasetPath);
    if (!entry) throw new Error(`Not a listed dataset: ${datasetPath}`);
    const info = (await this.engine.openFolder(datasetPath)).find((d) => d.path === datasetPath);
    if (!info) throw new Error(`No longer a dataset: ${datasetPath}`);
    entry.info = info;
    return info;
  }

  /** List what `folder` holds; datasets already listed take over what was found now. */
  private add(folder: string, found: DatasetInfo[]): DatasetEntry[] {
    for (const info of found) {
      const entry = this.entries.find((e) => e.info.path === info.path);
      if (!entry) this.entries.push({ info, source: "added", folders: [folder] });
      else {
        entry.info = info;
        if (entry.source === "added") entry.folders = addPaths(entry.folders, [folder]);
      }
    }
    return this.entries.filter((e) => found.some((f) => f.path === e.info.path));
  }
}
