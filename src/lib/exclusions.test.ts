import { describe, expect, it } from "vitest";
import { readExclusions, toggled, writeExclusions } from "./exclusions";

function memory(init: Record<string, string> = {}) {
  const m = new Map(Object.entries(init));
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), m };
}

describe("excluded training images", () => {
  it("are remembered per dataset, sorted and without repeats", () => {
    const s = memory();
    expect(readExclusions(s, "/a")).toEqual([]);
    writeExclusions(s, "/a", ["ok_2.png", "ok_1.png", "ok_2.png"]);
    expect(readExclusions(s, "/a")).toEqual(["ok_1.png", "ok_2.png"]);
    expect(readExclusions(s, "/b")).toEqual([]);
  });

  it("ignore what is not a list of names", () => {
    expect(readExclusions(memory({ "kizuki.exclude:/a": "{bad" }), "/a")).toEqual([]);
    expect(readExclusions(memory({ "kizuki.exclude:/a": '"x"' }), "/a")).toEqual([]);
    expect(readExclusions(memory({ "kizuki.exclude:/a": '["x", 3, null]' }), "/a")).toEqual(["x"]);
  });

  it("toggle one name in or out", () => {
    expect(toggled(["b"], "a")).toEqual(["a", "b"]);
    expect(toggled(["a", "b"], "a")).toEqual(["b"]);
  });
});
