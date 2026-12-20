import { describe, expect, it } from "vitest";
import { exportLayout, VIEW_SIZE, viewSize } from "./draw";

describe("viewSize", () => {
  it("keeps the source aspect ratio within the view box", () => {
    expect(viewSize()).toEqual({ w: VIEW_SIZE, h: VIEW_SIZE });
    expect(viewSize(320 / 240)).toEqual({ w: 320, h: 240 });
    expect(viewSize(0.5)).toEqual({ w: 160, h: 320 });
  });
});

describe("exportLayout", () => {
  it("puts three views side by side under a caption line", () => {
    const l = exportLayout(320 / 240);
    expect(l.panel).toEqual({ w: 320, h: 240 });
    expect(l.xs).toEqual([l.gap, 320 + 2 * l.gap, 640 + 3 * l.gap]);
    expect(l.width).toBe(3 * 320 + 4 * l.gap);
    expect(l.y).toBe(l.caption);
    expect(l.height).toBe(l.caption + 240 + l.gap);
  });
});
