import { describe, expect, it } from "vitest";
import ja from "../i18n/ja.json";
import en from "../i18n/en.json";
import { OUTCOME_KEYS, outcome } from "./outcome";

describe("outcome", () => {
  it("names each verdict against the label taken from the file name", () => {
    expect(outcome("NG", "NG")).toBe("hit");
    expect(outcome("OK", "OK")).toBe("correct_ok");
    expect(outcome("NG", "OK")).toBe("missed");
    expect(outcome("OK", "NG")).toBe("false_alarm");
  });

  it("has no outcome for unlabelled images", () => {
    expect(outcome(null, "NG")).toBeNull();
    expect(outcome(null, "OK")).toBeNull();
  });

  it("has wording and help text in both languages", () => {
    for (const key of [...Object.values(OUTCOME_KEYS), "verdictHeader", "outcomeHeader", "listLegend", "noLabel", "outcomeCorrect", "imageHeader"]) {
      expect((ja as Record<string, string>)[key], key).toBeTruthy();
      expect((en as Record<string, string>)[key], key).toBeTruthy();
    }
  });
});
