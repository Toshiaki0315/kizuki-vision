// @vitest-environment jsdom
/** Canvas drawing against a recording 2D context (jsdom has none). */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { decodePng, drawDetected, exportImagePng } from "./draw";

if (typeof ImageData === "undefined") {
  (globalThis as { ImageData?: unknown }).ImageData = class {
    constructor(
      public data: Uint8ClampedArray,
      public width: number,
      public height: number,
    ) {}
  };
}

/** Every call on any canvas's 2D context, as "name(args)". */
let calls: string[] = [];

beforeEach(() => {
  calls = [];
  const ctx = new Proxy(
    {},
    {
      get: (_t, prop) =>
        prop === "getImageData"
          ? (_x: number, _y: number, w: number, h: number) => new ImageData(new Uint8ClampedArray(w * h * 4).fill(7), w, h)
          : (...args: unknown[]) => void calls.push(`${String(prop)}(${args.filter((a) => typeof a !== "object").join(",")})`),
      set: () => true,
    },
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as unknown as CanvasRenderingContext2D);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** An Image that "loads" (or fails) as soon as its src is set. */
function fakeImage(fail: boolean) {
  return class {
    width = 3;
    height = 2;
    onload: (() => void) | null = null;
    onerror: ((e: unknown) => void) | null = null;
    set src(_v: string) {
      queueMicrotask(() => (fail ? this.onerror?.("broken") : this.onload?.()));
    }
  };
}

describe("decodePng", () => {
  it("decodes to pixels once per content", async () => {
    vi.stubGlobal("Image", fakeImage(false));
    const a = decodePng("QUFB");
    expect(decodePng("QUFB")).toBe(a);
    const px = await a;
    expect([px.width, px.height]).toEqual([3, 2]);
    expect(px.data[0]).toBe(7);
  });

  it("rejects an image that cannot be decoded", async () => {
    vi.stubGlobal("Image", fakeImage(true));
    await expect(decodePng("QkJC")).rejects.toBe("broken");
  });
});

describe("drawDetected", () => {
  const input = new ImageData(new Uint8ClampedArray(4 * 4 * 4), 4, 4);

  it("outlines each ground-truth pixel edge that borders a normal pixel", () => {
    const gt = new Uint8Array(16);
    gt[5] = 1; // one pixel at (1, 1): four edges
    drawDetected(document.createElement("canvas"), input, new Uint8Array(16), [], gt);
    expect(calls.filter((c) => c.startsWith("moveTo"))).toHaveLength(4);
    expect(calls).toContain("stroke()");
    gt[6] = 1; // its right neighbour: the shared edge is not drawn
    calls = [];
    drawDetected(document.createElement("canvas"), input, new Uint8Array(16), [], gt);
    expect(calls.filter((c) => c.startsWith("moveTo"))).toHaveLength(6);
  });

  it("skips the outline without a ground truth", () => {
    drawDetected(document.createElement("canvas"), input, new Uint8Array(16), [], null);
    expect(calls.some((c) => c.startsWith("moveTo"))).toBe(false);
  });
});

describe("exportImagePng", () => {
  it("draws the three views and the caption into one PNG", () => {
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue("data:image/png;base64,UE5H");
    const input = new ImageData(new Uint8ClampedArray(2 * 2 * 4), 2, 2);
    const png = exportImagePng(input, [0, 1, 0, 1], [0, 1, 0, 0], [], null, "ng_0.png: NG");
    expect(png).toBe("UE5H");
    expect(calls.filter((c) => c.startsWith("fillText"))).toEqual([expect.stringMatching(/^fillText\(ng_0\.png: NG,/)]);
    // The three views go side by side.
    expect(calls.filter((c) => c.startsWith("drawImage(")).length).toBeGreaterThanOrEqual(3);
  });
});
