import { describe, expect, it } from "vitest";
import en from "../i18n/en.json";
import ja from "../i18n/ja.json";
import { localize, t } from "./i18n";

describe("messages", () => {
  it("ja and en define the same keys", () => {
    expect(Object.keys(ja).sort()).toEqual(Object.keys(en).sort());
  });

  it("no message is empty", () => {
    for (const v of [...Object.values(ja), ...Object.values(en)]) expect(v).not.toBe("");
  });
});

describe("t", () => {
  it("looks up by language", () => {
    expect(t("ja", "threshold")).toBe(ja.threshold);
    expect(t("en", "threshold")).toBe(en.threshold);
  });

  it("fills {placeholders}", () => {
    expect(t("en", "trainCount", { n: 10 })).toBe("Normal train: 10 images");
  });

  it("falls back to the key for unknown messages", () => {
    expect(t("en", "no.such.key" as never)).toBe("no.such.key");
  });
});

describe("localize", () => {
  it("picks the language and falls back to the other one", () => {
    expect(localize({ ja: "あ", en: "a" }, "en")).toBe("a");
    expect(localize({ ja: "あ" }, "en")).toBe("あ");
    expect(localize({ en: ["x"] }, "ja")).toEqual(["x"]);
  });
});
