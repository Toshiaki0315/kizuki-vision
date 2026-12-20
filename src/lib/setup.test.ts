import { describe, expect, it } from "vitest";
import { t } from "./i18n";
import { describeSetup, type EnvStatus } from "./setup";

const base: EnvStatus = {
  ready: false,
  problem: "no_python",
  python: "/repo/.venv/bin/python",
  python_version: null,
  min_python: null,
  missing: [],
  detail: "",
  setup_command: "bash '/repo/scripts/setup_python.sh'",
};

const text = (s: EnvStatus, lang: "ja" | "en" = "ja") => {
  const d = describeSetup(s);
  return { ...d, reason: t(lang, d.reason.key, d.reason.vars) };
};

describe("describeSetup", () => {
  it("explains a missing interpreter and always offers the script", () => {
    const d = text(base);
    expect(d.reason).toContain("/repo/.venv/bin/python");
    expect(d.command).toBe("bash '/repo/scripts/setup_python.sh'");
    expect(d.detail).toBeNull();
  });

  it("names the missing packages", () => {
    const d = text({ ...base, problem: "missing_packages", python_version: "3.12.1", missing: ["numpy", "pillow"] }, "en");
    expect(d.reason).toContain("numpy, pillow");
  });

  it("gives the found and the required Python version", () => {
    const d = text({ ...base, problem: "python_too_old", python_version: "3.9.6", min_python: "3.10" });
    expect(d.reason).toContain("3.9.6");
    expect(d.reason).toContain("3.10");
  });

  it("puts a question mark for a version the check could not read", () => {
    expect(text({ ...base, problem: "python_too_old" }).reason).toBe(t("ja", "setupTooOld", { version: "?", min: "?" }));
  });

  it("shows the error output when the check itself failed", () => {
    const d = text({ ...base, problem: "check_failed", detail: "Traceback: boom" });
    expect(d.detail).toBe("Traceback: boom");
  });

  it("has every message in both languages", () => {
    for (const problem of ["no_python", "python_too_old", "missing_packages", "check_failed"] as const) {
      const d = describeSetup({ ...base, problem, missing: ["x"], python_version: "3.9", min_python: "3.10" });
      for (const lang of ["ja", "en"] as const) {
        expect(t(lang, d.reason.key, d.reason.vars)).not.toMatch(/\{\w+\}/);
      }
    }
  });

  it("asks to reinstall the app when its own environment is broken, with no script to run", () => {
    const d = text({ ...base, bundled: true, setup_command: "", problem: "missing_packages", missing: ["torch"], detail: "boom" });
    expect(d.reason).toContain("入れ直してください");
    expect(d.command).toBeNull();
    expect(d.detail).toBe("boom");
    expect(text({ ...base, bundled: true, detail: "" }).detail).toBeNull();
  });
});
