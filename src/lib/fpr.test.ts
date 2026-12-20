import { describe, expect, it } from "vitest";
import { ALLOWED_FPRS, readAllowedFpr, writeAllowedFpr } from "./fpr";

function memory(initial: string | null = null) {
  let v = initial;
  return { getItem: () => v, setItem: (_k: string, x: string) => void (v = x) };
}

describe("allowed false-positive rate setting", () => {
  it("offers a few rates starting at zero", () => {
    expect(ALLOWED_FPRS[0]).toBe(0);
    expect(ALLOWED_FPRS.every((r) => r >= 0 && r < 1)).toBe(true);
  });

  it("is remembered and falls back to zero", () => {
    const s = memory();
    expect(readAllowedFpr(s)).toBe(0);
    writeAllowedFpr(s, 0.05);
    expect(readAllowedFpr(s)).toBe(0.05);
    expect(readAllowedFpr(memory("0.33"))).toBe(0);
    expect(readAllowedFpr(memory("abc"))).toBe(0);
  });
});
