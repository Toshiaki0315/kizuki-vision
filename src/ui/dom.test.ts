import { describe, expect, it } from "vitest";
import { ciRange, fmt, pct } from "./dom";

describe("number formatting", () => {
  it("formats rates, numbers and intervals", () => {
    expect(pct(0.9)).toBe("90.0%");
    expect(pct(null)).toBe("—");
    expect(fmt(0.12345)).toBe("0.123");
    expect(fmt(Number.NaN)).toBe("—");
    expect(ciRange([0.5958, 0.9821])).toBe("60–98%");
    expect(ciRange([0, 1])).toBe("0–100%");
    expect(ciRange(null)).toBe("—");
  });
});
