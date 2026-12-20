import { describe, expect, it } from "vitest";
import { maxMinArea, readResolution, RESOLUTIONS, scaleMinArea, writeResolution } from "./resolution";

const memory = (v: string | null = null) => {
  let value = v;
  return { getItem: () => value, setItem: (_k: string, x: string) => void (value = x) };
};

describe("resolution", () => {
  it("offers long-side sizes starting at the default 64", () => {
    expect(RESOLUTIONS[0]).toBe(64);
    expect([...RESOLUTIONS].sort((a, b) => a - b)).toEqual([...RESOLUTIONS]);
  });

  it("keeps the same physical defect area when the resolution changes", () => {
    expect(scaleMinArea(20, 64, 128)).toBe(80);
    expect(scaleMinArea(80, 128, 64)).toBe(20);
    expect(scaleMinArea(1, 128, 64)).toBe(1);
    expect(scaleMinArea(20, 64, 96)).toBe(45);
  });

  it("scales the min-area slider range with the pixel count", () => {
    expect(maxMinArea(64)).toBe(200);
    expect(maxMinArea(128)).toBe(800);
  });

  it("remembers the choice and ignores unknown values", () => {
    const s = memory();
    expect(readResolution(s)).toBe(64);
    writeResolution(s, 128);
    expect(readResolution(s)).toBe(128);
    expect(readResolution(memory("77"))).toBe(64);
    expect(readResolution(memory("abc"))).toBe(64);
  });
});
