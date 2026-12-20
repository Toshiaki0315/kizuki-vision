import type { LabelVotes, TrainingVotes } from "./consensus";
import type { TrainingRow } from "./inspection";
import { describe, expect, it } from "vitest";
import type { CompareRow } from "./compare";
import type { AnalysisResult } from "./engine";
import {
  comparisonTable,
  labelCheckTable,
  trainingCheckTable,
  csvCell,
  exportFolderName,
  imageFileName,
  imageTable,
  safeName,
  settingsTable,
  stamp,
  toCsv,
} from "./exporter";
import type { MessageKey } from "./i18n";
import { Session } from "./session";

// Header labels are the message keys themselves, so the tests do not depend on wording.
const tr = (key: MessageKey) => key;

describe("csvCell / toCsv", () => {
  it("writes numbers and empty cells plainly", () => {
    expect(csvCell(0.5)).toBe("0.5");
    expect(csvCell(12)).toBe("12");
    expect(csvCell(null)).toBe("");
    expect(csvCell("ok_01.png")).toBe("ok_01.png");
  });

  it("quotes commas, quotes and line breaks", () => {
    expect(csvCell("a,b")).toBe('"a,b"');
    expect(csvCell('say "hi"')).toBe('"say ""hi"""');
    expect(csvCell("two\nlines")).toBe('"two\nlines"');
  });

  it("keeps a text cell from being read as a spreadsheet formula", () => {
    expect(csvCell("=SUM(A1)")).toBe("'=SUM(A1)");
    expect(csvCell("+1")).toBe("'+1");
    expect(csvCell("@x,y")).toBe("\"'@x,y\"");
    expect(csvCell(-1)).toBe("-1"); // real numbers stay numbers
  });

  it("starts with a BOM so Excel reads UTF-8, and ends rows with CRLF", () => {
    const csv = toCsv([["画像", "IoU"], ["ng_0.png", 0.75]]);
    expect(csv).toBe("\uFEFF画像,IoU\r\nng_0.png,0.75\r\n");
  });
});

describe("names", () => {
  it("replaces characters that are not allowed in file names", () => {
    expect(safeName('a/b\\c:d*e?f"g<h>i|j')).toBe("a_b_c_d_e_f_g_h_i_j");
    expect(safeName("  .hidden ")).toBe("_hidden");
    expect(safeName("")).toBe("_");
    expect(safeName("line\nbreak")).toBe("line_break");
  });

  it("stamps the local date and time", () => {
    expect(stamp(new Date(2026, 0, 2, 3, 4, 5))).toBe("20260102-030405");
  });

  it("names the export folder after the dataset, method and time", () => {
    expect(exportFolderName("基板配線", "patchcore_cnn", new Date(2026, 11, 20, 15, 30, 0))).toBe(
      "基板配線_patchcore_cnn_20261220-153000",
    );
    expect(exportFolderName("a/b", "m", new Date(2026, 0, 1))).toBe("a_b_m_20260101-000000");
  });

  it("numbers image files in list order and keeps them .png", () => {
    expect(imageFileName(0, "ng_bridge_00.png", 120)).toBe("images/001_ng_bridge_00.png");
    expect(imageFileName(9, "scan 1.jpg", 5)).toBe("images/010_scan 1.png");
    expect(imageFileName(1, "sub/x.bmp", 1500)).toBe("images/0002_sub_x.png");
  });
});

// 4x4 maps as in session.test.ts: "ng" has a 2x2 hot square, "ok" is flat.
const flat = (v: number) => Array(16).fill(v);
const ngMap = flat(0.1);
[5, 6, 9, 10].forEach((i) => (ngMap[i] = 0.8));
const gt = Array(16).fill(0);
[5, 6, 9].forEach((i) => (gt[i] = 1));
const result: AnalysisResult = {
  fit: {
    method: "m",
    width: 4,
    height: 4,
    auto_threshold: 0.5,
    calibration: {},
    calibration_maps: [flat(0.2)],
    train_names: null,
    excluded: [],
    excluded_maps: [],
    fit_ms: 12,
    cached: false,
  },
  images: [
    { image: "ng_0.png", expected: "NG", input_png: "", anomaly_map: ngMap, gt_mask: gt, inference_ms: 1.25 },
    { image: "ok_0.png", expected: "OK", input_png: "", anomaly_map: flat(0.3), gt_mask: null, inference_ms: 2 },
    { image: "x.png", expected: null, input_png: "", anomaly_map: flat(0.7), gt_mask: null, inference_ms: 3 },
  ],
};

describe("imageTable", () => {
  it("lists every image with its verdict, outcome, scores and IoU", () => {
    const s = new Session(result, 2);
    s.setThreshold(0.5);
    const [head, ng, ok, unlabeled] = imageTable(s, tr);
    expect(head).toEqual([
      "imageHeader",
      "expected",
      "verdictHeader",
      "outcomeHeader",
      "exportScore",
      "maxScore",
      "regions",
      "exportArea",
      "iou",
      "exportInferMs",
    ]);
    expect(ng).toEqual(["ng_0.png", "NG", "NG", "outcomeHit", 0.8, 0.8, 1, 4, 0.75, 1.25]);
    expect(ok).toEqual(["ok_0.png", "OK", "OK", "outcomeCorrectOk", 0.3, 0.3, 0, 0, null, 2]);
    expect(unlabeled).toEqual(["x.png", null, "NG", null, 0.7, 0.7, 1, 16, null, 3]);
  });

  it("rounds scores to 4 decimals", () => {
    const s = new Session({ ...result, images: [{ ...result.images[1], anomaly_map: flat(1 / 3) }] }, 2);
    const [, row] = imageTable(s, tr);
    expect(row[4]).toBe(0.3333);
  });
});

describe("comparisonTable", () => {
  const row: CompareRow = {
    method: "padim_lite",
    autoThreshold: 0.123456,
    imageAuroc: 0.9876,
    pixelAuroc: null,
    accuracy: 0.9,
    recall: 1,
    fpr: 0.1,
    meanIou: 0.33333,
    fitMs: 1234.567,
    inferMs: 2.345,
    ci: { accuracy: [0.5958, 0.9821], recall: [0.7225, 1], fpr: null },
  };

  it("leaves the interval cells blank (null) without labelled images", () => {
    const [, line] = comparisonTable([{ ...row, ci: { accuracy: null, recall: null, fpr: [0.01, 0.2] } }], (id) => id, tr);
    expect(line.slice(5, 7)).toEqual([null, null]);
    expect(line.slice(8, 10)).toEqual([null, null]);
  });

  it("has a header and one row per method with its display name", () => {
    const [head, line] = comparisonTable([row], (id) => `name:${id}`, tr);
    expect(head).toEqual([
      "method",
      "exportMethodId",
      "colAuroc",
      "colPixelAuroc",
      "colAccuracy",
      "exportAccuracyLow",
      "exportAccuracyHigh",
      "colRecall",
      "exportRecallLow",
      "exportRecallHigh",
      "colFpr",
      "exportFprLow",
      "exportFprHigh",
      "colIou",
      "autoThreshold",
      "exportFitMs",
      "exportInferMs",
    ]);
    expect(line).toEqual([
      "name:padim_lite", "padim_lite", 0.9876, null,
      0.9, 0.5958, 0.9821,
      1, 0.7225, 1,
      0.1, null, null,
      0.3333, 0.1235, 1234.6, 2.35,
    ]);
  });

  it("is only the header without rows", () => {
    expect(comparisonTable([], String, tr)).toHaveLength(1);
  });
});

describe("settingsTable", () => {
  it("lists the settings as name / value pairs", () => {
    const s = new Session(result, 2, 0.05);
    const table = settingsTable(
      {
        dataset: "基板配線",
        datasetPath: "/x/samples/基板配線",
        method: "PaDiM-Lite",
        methodId: "padim_lite",
        size: 64,
        preprocess: "align",
        session: s,
        exportedAt: new Date(2026, 11, 20, 9, 8, 7),
      },
      tr,
    );
    expect(table[0]).toEqual(["exportSetting", "exportValue"]);
    const get = (k: string) => table.find((r) => r[0] === k)?.[1];
    expect(get("dataset")).toBe("基板配線");
    expect(get("exportFolder")).toBe("/x/samples/基板配線");
    expect(get("method")).toBe("PaDiM-Lite");
    expect(get("exportMethodId")).toBe("padim_lite");
    expect(get("exportSize")).toBe(64);
    expect(get("preprocess")).toBe("preprocessAlign");
    expect(get("threshold")).toBeCloseTo(s.threshold, 4);
    expect(get("exportThresholdMode")).toBe("exportAuto");
    expect(get("allowedFpr")).toBe(0.05);
    expect(get("minArea")).toBe(2);
    expect(get("exportedAt")).toBe("2026-12-20 09:08:07");
    expect(get("exportExcluded")).toBe("");
  });

  it("names the training images left out of the fit", () => {
    const r = { ...result, fit: { ...result.fit, excluded: ["ok_3.png", "ok_7.png"], excluded_maps: [] } };
    const table = settingsTable(
      { dataset: "d", datasetPath: "/d", method: "m", methodId: "m", size: 64, preprocess: "none", session: new Session(r, 2), exportedAt: new Date() },
      tr,
    );
    expect(table.find((row) => row[0] === "exportExcluded")?.[1]).toBe("ok_3.png; ok_7.png");
  });

  it("says when the threshold was set by hand", () => {
    const s = new Session(result, 2);
    s.setThreshold(0.42);
    const table = settingsTable(
      { dataset: "d", datasetPath: "/d", method: "m", methodId: "m", size: 64, preprocess: "none", session: s, exportedAt: new Date() },
      tr,
    );
    expect(table.find((r) => r[0] === "exportThresholdMode")?.[1]).toBe("exportManual");
    expect(table.find((r) => r[0] === "threshold")?.[1]).toBe(0.42);
    expect(table.find((r) => r[0] === "preprocess")?.[1]).toBe("preprocessNone");
  });
});

describe("trainingCheckTable", () => {
  const rows: TrainingRow[] = [
    { index: 2, image: "ok_2.png", score: 0.91234, rank: 1, outlier: true, excluded: false },
    { index: 0, image: "ok_0.png", score: 0.2, rank: 2, outlier: false, excluded: false },
    { index: 0, image: "ok_9.png", score: 0.95, rank: null, outlier: false, excluded: true },
  ];

  it("lists the training images with this method's check", () => {
    const table = trainingCheckTable(rows, null, String, tr);
    expect(table[0]).toEqual([
      "imageHeader",
      "trainScoreHeader",
      "trainRank",
      "exportOutlier",
      "exportExcludedCol",
      "exportVotes",
      "exportVoters",
      "exportSuspicious",
      "consensusFlaggedBy",
    ]);
    expect(table[1]).toEqual(["ok_2.png", 0.9123, 1, "yes", "no", null, null, null, ""]);
    expect(table[3]).toEqual(["ok_9.png", 0.95, null, "no", "yes", null, null, null, ""]);
  });

  it("adds every method's tally when there is one", () => {
    const votes: TrainingVotes[] = [
      { image: "ok_2.png", flaggedBy: ["a", "b"], voters: 3, meanPercentile: 1, suspicious: true, excluded: false },
      { image: "ok_0.png", flaggedBy: [], voters: 3, meanPercentile: 0, suspicious: false, excluded: false },
    ];
    const table = trainingCheckTable(rows, votes, (id) => `name:${id}`, tr);
    expect(table[1].slice(5)).toEqual([2, 3, "yes", "name:a; name:b"]);
    expect(table[2].slice(5)).toEqual([0, 3, "no", ""]);
    expect(table[3].slice(5)).toEqual([null, null, null, ""]); // not in the tally
  });
});

describe("labelCheckTable", () => {
  it("lists the labelled test images with the methods that contradict them", () => {
    const votes: LabelVotes[] = [
      { image: "ng_2.png", index: 2, expected: "NG", against: ["a", "b"], voters: 2, suspicious: true },
      { image: "ok_0.png", index: 3, expected: "OK", against: [], voters: 2, suspicious: false },
    ];
    const table = labelCheckTable(votes, (id) => `name:${id}`, tr);
    expect(table[0]).toEqual(["imageHeader", "labelHeader", "exportAgainstCount", "exportVoters", "exportSuspicious", "labelAgainst"]);
    expect(table[1]).toEqual(["ng_2.png", "NG", 2, 2, "yes", "name:a; name:b"]);
    expect(table[2]).toEqual(["ok_0.png", "OK", 0, 2, "no", ""]);
  });
});
