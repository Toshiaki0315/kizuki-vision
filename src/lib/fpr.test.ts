import { describe, expect, it } from "vitest";
import { ALLOWED_FPRS, allowedNgCount, DEFAULT_ALLOWED_FPR, readAllowedFpr, writeAllowedFpr } from "./fpr";

function memory(initial: string | null = null) {
  let v = initial;
  return { getItem: () => v, setItem: (_k: string, x: string) => void (v = x) };
}

describe("allowed false-positive rate setting", () => {
  it("offers a few rates starting at zero", () => {
    expect(ALLOWED_FPRS[0]).toBe(0);
    expect(ALLOWED_FPRS.every((r) => r >= 0 && r < 1)).toBe(true);
  });

  it("defaults to 2% and is remembered", () => {
    expect(DEFAULT_ALLOWED_FPR).toBe(0.02);
    expect(ALLOWED_FPRS).toContain(DEFAULT_ALLOWED_FPR);
    const s = memory();
    expect(readAllowedFpr(s)).toBe(0.02);
    writeAllowedFpr(s, 0);
    expect(readAllowedFpr(s)).toBe(0); // a chosen 0% stays 0%
    writeAllowedFpr(s, 0.05);
    expect(readAllowedFpr(s)).toBe(0.05);
    expect(readAllowedFpr(memory("0.33"))).toBe(0.02);
    expect(readAllowedFpr(memory("abc"))).toBe(0.02);
    expect(readAllowedFpr(memory(""))).toBe(0.02);
  });

  it("turns the rate into the number of training images that may be NG", () => {
    expect(allowedNgCount(0.02, 10)).toBe(0);
    expect(allowedNgCount(0.02, 100)).toBe(2);
    expect(allowedNgCount(0.1, 10)).toBe(1);
    expect(allowedNgCount(0.05, 60)).toBe(3);
    expect(allowedNgCount(0, 100)).toBe(0);
  });
});
