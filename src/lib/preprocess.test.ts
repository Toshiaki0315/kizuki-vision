import { describe, expect, it } from "vitest";
import ja from "../i18n/ja.json";
import en from "../i18n/en.json";
import { PREPROCESSING } from "./engine";
import { preprocessLabelKey, readPreprocess, writePreprocess } from "./preprocess";

function store() {
  const m = new Map<string, string>();
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) };
}

describe("preprocess setting", () => {
  it("is remembered per dataset and falls back to none", () => {
    const s = store();
    expect(readPreprocess(s, "/data/screws")).toBe("none");
    writePreprocess(s, "/data/screws", "align");
    expect(readPreprocess(s, "/data/screws")).toBe("align");
    expect(readPreprocess(s, "/data/pcb")).toBe("none"); // alignment would wreck a board image
    s.setItem("kizuki.preprocess:/data/x", "blur");
    expect(readPreprocess(s, "/data/x")).toBe("none");
  });

  it("has a label in both languages for every choice", () => {
    for (const p of PREPROCESSING) {
      expect((ja as Record<string, string>)[preprocessLabelKey(p)]).toBeTruthy();
      expect((en as Record<string, string>)[preprocessLabelKey(p)]).toBeTruthy();
    }
    expect((ja as Record<string, string>).preprocessHint).toBeTruthy();
    expect((en as Record<string, string>).preprocessHint).toBeTruthy();
  });
});
