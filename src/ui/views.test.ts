// @vitest-environment jsdom
/** The view parts on their own: what each draws from its inputs. */
import { describe, expect, it, vi } from "vitest";
import type { CompareRow } from "../lib/compare";
import type { TrainingVotes } from "../lib/consensus";
import { t as tr, type MessageKey } from "../lib/i18n";
import type { EnvStatus } from "../lib/setup";
import { wilson } from "../lib/summary";
import styles from "../styles.css?raw";
import { compareControls, compareTable, nextSort, recommendation, searchResult } from "./compareView";
import { failureMessage, runExport } from "./exportRun";
import { methodList, votesItem } from "./lists";
import { withCi } from "./parts";
import { setupMain } from "./setup";

const t = (key: MessageKey, vars?: Record<string, string | number>) => tr("ja", key, vars);
const name = (id: string) => `手法 ${id}`;

const row = (method: string, correct: number, n: number, inferMs: number): CompareRow => ({
  method,
  autoThreshold: 0.5,
  imageAuroc: 0.9,
  pixelAuroc: null,
  accuracy: correct / n,
  recall: null,
  fpr: null,
  meanIou: null,
  fitMs: 100,
  inferMs,
  ci: { accuracy: wilson(correct, n), recall: null, fpr: null },
});

describe("nextSort", () => {
  it("turns the current column round, and starts a new one best first", () => {
    expect(nextSort({ key: "accuracy", dir: "desc" }, "accuracy")).toEqual({ key: "accuracy", dir: "asc" });
    expect(nextSort({ key: "accuracy", dir: "asc" }, "accuracy")).toEqual({ key: "accuracy", dir: "desc" });
    expect(nextSort({ key: "accuracy", dir: "desc" }, "inferMs")).toEqual({ key: "inferMs", dir: "asc" });
    expect(nextSort({ key: "inferMs", dir: "asc" }, "imageAuroc")).toEqual({ key: "imageAuroc", dir: "desc" });
  });
});

describe("compareView", () => {
  const clear = [row("a", 190, 200, 5), row("b", 100, 200, 1)];

  it("recommends a clearly more accurate method, and says how many are still to analyse", () => {
    const use = vi.fn();
    const [box] = recommendation(t, clear, 2, "b", name, use);
    expect(box.textContent).toContain("おすすめ: 手法 a");
    expect(box.textContent).toContain(t("recommendClear"));
    expect(box.textContent).toContain(t("recommendPartial", { n: 2 }));
    box.querySelector("button")!.click();
    expect(use).toHaveBeenCalledWith("a");
    expect(recommendation(t, [clear[0]], 0, "a", name, use)).toEqual([]); // needs two
  });

  it("separates with Japanese marks only in Japanese", () => {
    const en = (key: MessageKey, vars?: Record<string, string | number>) => tr("en", key, vars);
    const id = (m: string) => `Method ${m}`;
    const tied = [row("a", 100, 100, 5), row("b", 100, 100, 1), row("c", 100, 100, 9)];
    const setting = { size: 128, preprocess: "align" as const };
    const text = (tr_: typeof t) =>
      [
        ...recommendation(tr_, tied, 0, "c", id, () => {}),
        ...searchResult(tr_, { results: [{ setting, rows: tied }], errors: ["x", "y"], stale: false }, { setting, method: "c" }, id, () => {}),
      ]
        .map((e) => e.textContent)
        .join("\n");
    expect(text(en)).not.toMatch(/[、・。]/);
    expect(text(en)).toContain("Method a, Method c");
    expect(text(en)).toContain("x, y");
    expect(text(en)).toContain("128 px · ");
    expect(text(t)).toContain("Method a、Method c");
    expect(text(t)).toContain("128 px・");
  });

  it("shows the search outcome with no labelled images, and a clear winner", () => {
    const setting = { size: 64, preprocess: "none" as const };
    const none = searchResult(t, { results: [], errors: [], stale: false }, { setting, method: "a" }, name, () => {});
    expect(none[0].textContent).toContain(t("searchNoLabels"));
    const results = [
      { setting, rows: [clear[0]] },
      { setting: { size: 96, preprocess: "none" as const }, rows: [clear[1]] },
    ];
    const [box] = searchResult(t, { results, errors: [], stale: false }, { setting, method: "a" }, name, () => {});
    expect(box.textContent).toContain(t("searchClear"));
    expect(box.textContent).toContain(t("searchInUse"));
  });

  it("marks nothing as tied when no row has an interval", () => {
    const bare = { ...clear[0], accuracy: null, ci: { accuracy: null, recall: null, fpr: null } };
    const [, note] = compareTable(t, [bare], { key: "accuracy", dir: "desc" }, "a", name, () => {}, () => {});
    expect(note.textContent).toBe(t("compareCiNote"));
    const [, one] = compareTable(t, clear, { key: "accuracy", dir: "desc" }, "a", name, () => {}, () => {});
    expect(one.textContent).toBe(t("compareTieNone"));
  });

  it("shows the progress instead of the buttons while comparing", () => {
    const busy = compareControls(t, {
      compareProgress: "1/3",
      missing: 2,
      analysed: 1,
      searchProgress: null,
      errors: [],
      onCompare: () => {},
      onSearch: () => {},
      onCancelSearch: () => {},
    });
    expect(busy.textContent).toBe("1/3");
  });
});

describe("lists", () => {
  it("lists methods by name with the count, or none", () => {
    expect(methodList(t, [], 3, name)).toBe(`${t("none")} (0/3)`);
    expect(methodList(t, ["a", "b"], 3, name)).toBe(`手法 a${t("listSeparator")}手法 b (2/3)`);
  });

  it("marks a left-out training image in the all-methods check", () => {
    const v: TrainingVotes = { image: "ok_1.png", flaggedBy: [], voters: 3, meanPercentile: 0.5, suspicious: false, excluded: true };
    const item = votesItem(t, v, "", false, () => {});
    expect(item.className).toBe("image-item excluded");
    expect(item.textContent).toContain(t("trainExcludedChip"));
    const ok = votesItem(t, { ...v, excluded: false }, "", true, () => {});
    expect(ok.className).toBe("image-item selected");
    expect(ok.textContent).toContain("OK");
  });
});

describe("parts", () => {
  it("writes a rate alone when it has no interval", () => {
    expect(withCi(t, "50.0%", null).textContent).toBe("50.0%");
  });
});

describe("setupMain", () => {
  const status: EnvStatus = {
    ready: false,
    problem: "check_failed",
    python: "",
    python_version: null,
    min_python: null,
    missing: [],
    detail: "Traceback",
    setup_command: "bash setup.sh",
  };

  it("shows the error output of a failed check, and a running re-check", () => {
    const main = setupMain(t, { status, checking: true, retried: true }, () => {});
    expect(main.querySelector(".setup-detail")?.textContent).toBe("Traceback");
    expect(main.querySelector<HTMLButtonElement>(".setup-actions button")!.disabled).toBe(true);
    expect(main.textContent).toContain(t("setupChecking"));
    expect(main.textContent).not.toContain(t("setupStillNotReady")); // not while checking
  });

  it("has no command to copy for the app's own broken environment", () => {
    const main = setupMain(t, { status: { ...status, bundled: true }, checking: false, retried: true }, () => {});
    expect(main.querySelector(".setup-command")).toBeNull();
    expect(main.textContent).not.toContain(t("setupStillNotReady"));
  });
});

describe("runExport", () => {
  const engine = () => ({
    exportCreate: vi.fn(async (dir: string, n: string) => `${dir}/${n}`),
    exportWrite: vi.fn(async () => 1),
    exportDiscard: vi.fn(async () => true),
  });

  it("writes the tables, then the images in batches of 8, reporting progress", async () => {
    const e = engine();
    const progress: number[] = [];
    const out = await runExport(
      e,
      { dir: "/o", folderName: "x", tables: [{ path: "a.csv", text: "" }], images: 10, image: async (i) => ({ path: `${i}.png`, base64: "" }) },
      (d) => progress.push(d),
    );
    expect(out).toEqual({ ok: true, folder: "/o/x" });
    expect(e.exportWrite.mock.calls.map((c) => (c as unknown as [string, unknown[]])[1].length)).toEqual([1, 8, 2]);
    expect(progress).toEqual([0, 8, 10]);
  });

  it("reports a discard that itself fails as a folder left behind", async () => {
    const e = engine();
    e.exportWrite.mockRejectedValueOnce("disk full");
    e.exportDiscard.mockRejectedValueOnce("busy");
    const out = await runExport(e, { dir: "/o", folderName: "x", tables: [], images: 0, image: async () => ({ path: "", base64: "" }) }, () => {});
    expect(out).toEqual({ ok: false, error: "disk full", folder: "/o/x", discarded: false });
    expect(failureMessage(t, out as Extract<typeof out, { ok: false }>)).toBe(
      `${t("exportFailed", { error: "disk full" })} ${t("exportLeft", { path: "/o/x" })}`,
    );
  });
});

describe("compareControls", () => {
  it("gives a long error a line of its own, so the buttons keep their shape", () => {
    const controls = compareControls(t, {
      compareProgress: null,
      missing: 2,
      analysed: 12,
      searchProgress: null,
      errors: ["手法 a (a long message) ".repeat(20)],
      onCompare: vi.fn(),
      onSearch: vi.fn(),
      onCancelSearch: vi.fn(),
    });
    const sheet = document.createElement("style");
    sheet.textContent = styles;
    document.head.append(sheet);
    document.body.append(controls);
    try {
      expect(getComputedStyle(controls).flexWrap).toBe("wrap");
      expect(getComputedStyle(controls.querySelector(".error-text")!).flexBasis).toBe("100%");
      const buttons = [...controls.querySelectorAll("button")];
      expect(buttons).toHaveLength(2);
      for (const b of buttons) expect(getComputedStyle(b).flexShrink).toBe("0");
    } finally {
      sheet.remove();
      controls.remove();
    }
  });
});
