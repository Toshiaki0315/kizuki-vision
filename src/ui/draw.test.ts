import { describe, expect, it } from "vitest";
import { VIEW_SIZE, viewSize } from "./draw";

describe("viewSize", () => {
  it("keeps the source aspect ratio within the view box", () => {
    expect(viewSize()).toEqual({ w: VIEW_SIZE, h: VIEW_SIZE });
    expect(viewSize(320 / 240)).toEqual({ w: 320, h: 240 });
    expect(viewSize(0.5)).toEqual({ w: 160, h: 320 });
  });
});
