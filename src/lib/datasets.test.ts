import { describe, expect, it, vi } from "vitest";
import type { DatasetInfo } from "./engine";
import { addPaths, DatasetCatalog, readSavedFolders, writeSavedFolders } from "./datasets";

const ds = (path: string): DatasetInfo => ({
  name: path.split("/").pop()!,
  path,
  train_count: 1,
  has_ground_truth: false,
  test: [],
});

const memory = (initial: Record<string, string> = {}) => {
  const data = { ...initial };
  return {
    getItem: (k: string) => (k in data ? data[k] : null),
    setItem: (k: string, v: string) => void (data[k] = v),
    data,
  };
};

describe("saved folders", () => {
  it("round-trips through storage", () => {
    const s = memory();
    writeSavedFolders(s, ["/a", "/b"]);
    expect(readSavedFolders(s)).toEqual(["/a", "/b"]);
  });

  it("ignores missing or broken storage", () => {
    expect(readSavedFolders(memory())).toEqual([]);
    expect(readSavedFolders(memory({ "kizuki.folders": "{nope" }))).toEqual([]);
    expect(readSavedFolders(memory({ "kizuki.folders": '{"a":1}' }))).toEqual([]);
    expect(readSavedFolders(memory({ "kizuki.folders": '["/a", 3]' }))).toEqual(["/a"]);
  });

  it("adds paths without duplicates", () => {
    expect(addPaths(["/a"], ["/b", "/a", "/b"])).toEqual(["/a", "/b"]);
  });
});

describe("DatasetCatalog", () => {
  const engine = () => ({
    listDatasets: vi.fn(async (_root: string) => [ds("/repo/samples/S1")]),
    openFolder: vi.fn(async (path: string) => {
      if (path === "/gone") throw "Folder not found: /gone";
      if (path === "/many") return [ds("/many/A"), ds("/many/B")];
      return [ds(path)];
    }),
  });

  it("loads samples plus saved folders, reporting folders that cannot be opened", async () => {
    const storage = memory({ "kizuki.folders": '["/x/Mine", "/gone"]' });
    const cat = new DatasetCatalog(engine(), storage);
    const failed = await cat.load("/repo/samples");
    expect(cat.entries.map((e) => [e.info.path, e.source])).toEqual([
      ["/repo/samples/S1", "samples"],
      ["/x/Mine", "added"],
    ]);
    expect(failed).toEqual([{ path: "/gone", error: "Folder not found: /gone" }]);
    expect(readSavedFolders(storage)).toEqual(["/x/Mine", "/gone"]);
  });

  it("opens a folder of datasets, remembers it and returns the new entries", async () => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    const added = await cat.open("/many");
    expect(added.map((e) => e.info.path)).toEqual(["/many/A", "/many/B"]);
    expect(cat.entries).toHaveLength(3);
    expect(readSavedFolders(storage)).toEqual(["/many"]);
    await cat.open("/many");
    expect(cat.entries).toHaveLength(3);
  });

  it("does not duplicate a sample dataset opened again", async () => {
    const cat = new DatasetCatalog(engine(), memory());
    await cat.load("/repo/samples");
    await cat.open("/repo/samples/S1");
    expect(cat.entries.map((e) => e.source)).toEqual(["samples"]);
  });

  it("forgets an added folder and its datasets", async () => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    await cat.open("/many");
    await cat.open("/x/Mine");
    cat.remove("/many/B");
    expect(cat.entries.map((e) => e.info.path)).toEqual(["/repo/samples/S1", "/x/Mine"]);
    expect(readSavedFolders(storage)).toEqual(["/x/Mine"]);
  });

  it("keeps the samples and unknown paths when asked to remove them", async () => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    cat.remove("/repo/samples/S1");
    cat.remove("/nowhere");
    expect(cat.entries.map((e) => e.info.path)).toEqual(["/repo/samples/S1"]);
  });

  it("propagates open errors and keeps state unchanged", async () => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    await expect(cat.open("/gone")).rejects.toBe("Folder not found: /gone");
    expect(cat.entries).toHaveLength(1);
    expect(readSavedFolders(storage)).toEqual([]);
  });

  it("reads a dataset again after its folder changed, keeping its place and source", async () => {
    const e = engine();
    const c = new DatasetCatalog(e, memory());
    await c.load("/repo/samples");
    const more: DatasetInfo = { ...ds("/repo/samples/S1"), train_count: 9 };
    e.openFolder.mockResolvedValueOnce([more]);
    expect(await c.refresh("/repo/samples/S1")).toEqual(more);
    expect(e.openFolder).toHaveBeenLastCalledWith("/repo/samples/S1");
    expect(c.entries).toEqual([{ info: more, source: "samples", folders: [] }]);
    // No longer a dataset (train/ was removed, say): the entry stays as it was.
    e.openFolder.mockResolvedValueOnce([]);
    await expect(c.refresh("/repo/samples/S1")).rejects.toThrow();
    expect(c.entries[0].info).toEqual(more);
    await expect(c.refresh("/unknown")).rejects.toThrow();
  });

  it.each([
    [["/many", "/many/A"]],
    [["/many/A", "/many"]],
  ])("keeps a removed dataset off the list after a restart, opened as %j", async (folders) => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    for (const f of folders) await cat.open(f);
    cat.remove("/many/A");
    const next = new DatasetCatalog(engine(), storage);
    await next.load("/repo/samples");
    for (const c of [cat, next]) expect(c.entries.map((e) => e.info.path)).toEqual(["/repo/samples/S1"]);
  });

  it("keeps a dataset opened by itself when the folder around it is removed", async () => {
    const storage = memory();
    const cat = new DatasetCatalog(engine(), storage);
    await cat.load("/repo/samples");
    await cat.open("/many");
    await cat.open("/many/A");
    cat.remove("/many/B");
    expect(cat.entries.map((e) => e.info.path)).toEqual(["/repo/samples/S1", "/many/A"]);
    expect(readSavedFolders(storage)).toEqual(["/many/A"]);
  });

  it("takes over what a folder opened again holds now", async () => {
    const e = engine();
    const cat = new DatasetCatalog(e, memory());
    await cat.load("/repo/samples");
    await cat.open("/x/Mine");
    e.openFolder.mockResolvedValueOnce([{ ...ds("/x/Mine"), train_count: 7 }]);
    expect((await cat.open("/x/Mine"))[0].info.train_count).toBe(7);
    expect(cat.entries).toHaveLength(2);
  });
});
