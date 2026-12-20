import { describe, expect, it } from "vitest";
import { labelConsensus, trainingConsensus, trustedMethods } from "./consensus";

describe("trustedMethods", () => {
  it("takes the methods that tell defects apart well", () => {
    const rows = [
      { method: "a", imageAuroc: 0.95 },
      { method: "b", imageAuroc: 0.6 },
      { method: "c", imageAuroc: 0.91 },
    ];
    expect(trustedMethods(rows)).toEqual(["a", "c"]);
  });

  it("falls back to the best three when fewer than two are good", () => {
    const rows = [
      { method: "a", imageAuroc: 0.7 },
      { method: "b", imageAuroc: 0.95 },
      { method: "c", imageAuroc: 0.6 },
      { method: "d", imageAuroc: 0.8 },
      { method: "e", imageAuroc: null },
    ];
    expect(trustedMethods(rows)).toEqual(["b", "d", "a"]);
  });

  it("prefers pixel AUROC, which one wrong image label barely moves", () => {
    const rows = [
      { method: "a", imageAuroc: 0.62, pixelAuroc: 0.99 },
      { method: "b", imageAuroc: 0.96, pixelAuroc: 0.85 },
      { method: "c", imageAuroc: 0.7, pixelAuroc: 0.95 },
      { method: "d", imageAuroc: 0.95 }, // no masks for this one
    ];
    expect(trustedMethods(rows)).toEqual(["a", "c", "d"]);
  });

  it("then drops the masked methods far behind the best at telling whole images apart", () => {
    // Pixel AUROC comes easily on mostly-background images (screws): image AUROC decides among them.
    const rows = [
      { method: "cnn1", imageAuroc: 0.96, pixelAuroc: 0.97 },
      { method: "cnn2", imageAuroc: 0.93, pixelAuroc: 0.98 },
      { method: "pca", imageAuroc: 0.57, pixelAuroc: 0.94 },
      { method: "gmm", imageAuroc: 0.56, pixelAuroc: 0.94 },
      { method: "maha", imageAuroc: 0.82, pixelAuroc: 0.93 },
    ];
    expect(trustedMethods(rows)).toEqual(["cnn1", "cnn2", "maha"]); // within 0.15 of 0.96
  });

  it("keeps the best two at telling images apart when only one is close to the best", () => {
    const rows = [
      { method: "a", imageAuroc: 0.99, pixelAuroc: 0.95 },
      { method: "b", imageAuroc: 0.7, pixelAuroc: 0.95 },
      { method: "c", imageAuroc: 0.6, pixelAuroc: 0.95 },
    ];
    expect(trustedMethods(rows)).toEqual(["a", "b"]);
  });

  it("uses every method when nothing is labelled", () => {
    expect(trustedMethods([{ method: "a", imageAuroc: null }, { method: "b", imageAuroc: null }])).toEqual(["a", "b"]);
  });
});

describe("trainingConsensus", () => {
  const names = ["a", "b", "c", "d", "e", "f"];
  const m = (method: string, scores: number[], excluded: { names: string[]; scores: number[] } = { names: [], scores: [] }) => ({
    method,
    names,
    scores,
    excludedNames: excluded.names,
    excludedScores: excluded.scores,
  });

  it("counts the methods that find an image far above the others", () => {
    const votes = trainingConsensus([
      m("x", [0.2, 0.21, 0.9, 0.22, 0.23, 0.24]),
      m("y", [0.3, 0.31, 0.95, 0.32, 0.33, 0.34]),
      m("z", [0.9, 0.2, 0.21, 0.22, 0.23, 0.24]),
    ]);
    expect(votes[0]).toMatchObject({ image: "c", flaggedBy: ["x", "y"], voters: 3, suspicious: true, excluded: false });
    expect(votes[1]).toMatchObject({ image: "a", flaggedBy: ["z"], suspicious: false });
    expect(votes.filter((v) => v.suspicious).map((v) => v.image)).toEqual(["c"]);
  });

  it("ranks by how high the image scores among the training images on average", () => {
    const votes = trainingConsensus([m("x", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), m("y", [0.1, 0.2, 0.3, 0.4, 0.6, 0.5])]);
    expect(votes.map((v) => v.image)).toEqual(["e", "f", "d", "c", "b", "a"]);
    expect(votes[0].meanPercentile).toBeCloseTo(0.9);
    expect(votes[5].meanPercentile).toBe(0);
  });

  it("puts the left-out images last, flagged against each method's line", () => {
    const votes = trainingConsensus([
      m("x", [0.2, 0.21, 0.22, 0.23, 0.24, 0.25], { names: ["g"], scores: [0.9] }),
      m("y", [0.2, 0.21, 0.22, 0.23, 0.24, 0.25], { names: ["g"], scores: [0.22] }),
    ]);
    expect(votes.at(-1)).toMatchObject({ image: "g", excluded: true, flaggedBy: ["x"], voters: 2, suspicious: true });
  });

  it("is empty without methods", () => {
    expect(trainingConsensus([])).toEqual([]);
  });
});

describe("labelConsensus", () => {
  const img = (image: string, expected: "OK" | "NG" | null, score: number) => ({ image, expected, score });
  const method = (name: string, threshold: number, scores: number[]) => ({
    method: name,
    threshold,
    typicalNormal: 0.3,
    images: [img("ng_0", "NG", scores[0]), img("ok_0", "OK", scores[1]), img("ok_1", "OK", scores[2]), img("x", null, scores[3])],
  });

  it("lists the labelled images most methods judge the other way", () => {
    const votes = labelConsensus([method("a", 0.5, [0.2, 0.9, 0.1, 0.9]), method("b", 0.5, [0.3, 0.8, 0.1, 0.9]), method("c", 0.5, [0.9, 0.1, 0.1, 0.9])]);
    expect(votes.map((v) => v.image)).toEqual(["ng_0", "ok_0", "ok_1"]); // unlabelled left out
    expect(votes[0]).toMatchObject({ image: "ng_0", index: 0, expected: "NG", against: ["a", "b"], voters: 3, suspicious: true });
    expect(votes[1]).toMatchObject({ image: "ok_0", against: ["a", "b"], suspicious: true });
    expect(votes[2]).toMatchObject({ image: "ok_1", against: [], suspicious: false });
  });

  it("needs more than half of at least two methods", () => {
    expect(labelConsensus([method("a", 0.5, [0.2, 0.1, 0.1, 0])])[0].suspicious).toBe(false);
    const split = labelConsensus([method("a", 0.5, [0.2, 0.1, 0.1, 0]), method("b", 0.5, [0.9, 0.1, 0.1, 0]), method("c", 0.5, [0.9, 0.1, 0.1, 0])]);
    expect(split[0]).toMatchObject({ against: ["a"], suspicious: false });
    const five = (against: number) =>
      labelConsensus(
        Array.from({ length: 5 }, (_, i) => method(`m${i}`, 0.5, [i < against ? 0.2 : 0.9, 0.1, 0.1, 0])),
      )[0].suspicious;
    expect(five(3)).toBe(true);
    expect(five(2)).toBe(false);
    const two = (against: number) =>
      labelConsensus([method("a", 0.5, [against > 0 ? 0.2 : 0.9, 0.1, 0.1, 0]), method("b", 0.5, [against > 1 ? 0.2 : 0.9, 0.1, 0.1, 0])])[0]
        .suspicious;
    expect(two(2)).toBe(true);
    expect(two(1)).toBe(false);
  });

  it("counts an ok_ image at the threshold as NG, like the verdict", () => {
    const votes = labelConsensus([method("a", 0.5, [0.5, 0.5, 0.1, 0])]);
    expect(votes.find((v) => v.image === "ok_0")?.against).toEqual(["a"]);
  });

  it("doubts an ng_ image only where it looks like a typical normal, not where it is merely missed", () => {
    // 0.4: below the threshold (missed) but above most normals: a faint defect, not a wrong label.
    expect(labelConsensus([method("a", 0.5, [0.4, 0.1, 0.1, 0])])[0].against).toEqual([]);
    expect(labelConsensus([method("a", 0.5, [0.3, 0.1, 0.1, 0])])[0].against).toEqual(["a"]);
  });
});
