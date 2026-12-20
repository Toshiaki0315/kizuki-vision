"""Run several anomaly detectors on the same data and summarize them side by side.

Usage:
    python -m methods.compare --train-dir samples/PCB-Solder/train \
        --test-dir samples/PCB-Solder/test [--methods a,b] [--format table]

Test images named ``ok_*`` / ``ng_*`` are scored against their expected label.
Threshold-free metrics are reported too: image AUROC (max score per image) and,
when ground-truth masks exist (``--gt-dir``, default ``<test-dir>/../ground_truth``),
pixel AUROC and IoU of the detected defect region.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from methods.base import CALIBRATION_STRATEGIES, defect_mask
from methods.registry import discover_methods
from methods.run_method import IMAGE_EXTS, Size, load_folder, resize_to

_LABEL_RE = re.compile(r"^(ok|ng)(?=[_\-.\s\d]|$)", re.IGNORECASE)


def expected_label(filename: str) -> Optional[str]:
    """Return ``"OK"`` / ``"NG"`` from an ``ok_``/``ng_`` file-name prefix, else ``None``."""
    m = _LABEL_RE.match(filename)
    return m.group(1).upper() if m else None


def auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Area under the ROC curve (ties count half); ``None`` if only one class is present."""
    y = np.asarray(labels, dtype=bool)
    if y.all() or not y.any():
        return None
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, np.asarray(scores, dtype=float))), 4)


def iou(pred: np.ndarray, gt: np.ndarray) -> Optional[float]:
    """Intersection over union of two boolean masks; ``None`` if both are empty."""
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return None
    return round(float(np.logical_and(pred, gt).sum() / union), 4)


def load_masks(folder: str, size: Size = 64) -> Dict[str, np.ndarray]:
    """Load ground-truth masks (white = defect) keyed by file name, resized with nearest neighbour."""
    from PIL import Image
    root = Path(folder)
    if not root.is_dir():
        return {}
    masks = {}
    for path in sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        arr = np.asarray(Image.open(path).convert("L").resize(resize_to(size), Image.NEAREST))
        masks[path.name] = arr > 127
    return masks


def _evaluate(det, test_items, threshold, min_area, masks):
    results, img_labels, img_scores, px_labels, px_scores, ious = [], [], [], [], [], []
    for name, img in test_items:
        res = det.detect(img, score_threshold=threshold, min_defect_area=min_area)
        exp = expected_label(name)
        gt = masks.get(name)
        if exp == "OK" and gt is None:
            gt = np.zeros(img.shape[:2], dtype=bool)
        amap = det.anomaly_map(img)

        img_iou = None
        if exp == "NG" and gt is not None:
            img_iou = iou(defect_mask(amap >= res["applied_threshold"], min_area), gt)
            ious.append(img_iou)
        if exp is not None:
            img_labels.append(exp == "NG")
            img_scores.append(res["max_score"])
            if gt is not None and (exp == "OK" or name in masks):
                px_labels.append(gt.ravel())
                px_scores.append(amap.ravel())

        results.append({
            "image": name,
            "label": res["label"],
            "expected": exp,
            "correct": None if exp is None else res["label"] == exp,
            "max_score": res["max_score"],
            "defect_area": res["defect_area"],
            "iou": img_iou,
            "inference_ms": res["inference_ms"],
            "applied_threshold": res["applied_threshold"],
        })

    has_gt_ng = any(n in masks and expected_label(n) == "NG" for n, _ in test_items)
    pixel_auc = auroc(np.concatenate(px_labels), np.concatenate(px_scores)) if px_labels and has_gt_ng else None
    valid_ious = [v for v in ious if v is not None]
    return results, {
        "image_auroc": auroc(img_labels, img_scores),
        "pixel_auroc": pixel_auc,
        "mean_iou": round(float(np.mean(valid_ious)), 4) if valid_ious else None,
    }


def compare_methods(
    train_images: np.ndarray,
    test_items: Sequence[Tuple[str, np.ndarray]],
    method_ids: Optional[Sequence[str]] = None,
    threshold: Optional[float] = None,
    min_area: int = 20,
    calibration: str = "loo",
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    registry = discover_methods()
    ids = list(method_ids) if method_ids else list(registry)
    unknown = [m for m in ids if m not in registry]
    if unknown:
        raise ValueError(f"Unknown method: {', '.join(unknown)}")

    masks = masks or {}
    methods: List[Dict[str, Any]] = []
    for method_id in ids:
        cls = registry[method_id]
        t0 = time.perf_counter()
        det = cls().fit_calibrate(train_images, strategy=calibration, min_area=min_area)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        results, metrics = _evaluate(det, test_items, threshold, min_area, masks)

        judged = [r["correct"] for r in results if r["correct"] is not None]
        methods.append({
            "method_id": method_id,
            "name": cls.METADATA.to_dict()["name"],
            "auto_threshold": det.auto_threshold_,
            "calibration": det.calibration_,
            "fit_ms": round(fit_ms, 2),
            "evaluated": len(judged),
            "accuracy": round(sum(judged) / len(judged), 4) if judged else None,
            **metrics,
            "mean_inference_ms": round(float(np.mean([r["inference_ms"] for r in results])), 2),
            "results": results,
        })
    return {"threshold": threshold, "min_area": min_area, "calibration": calibration, "methods": methods}


def format_table(report: Dict[str, Any]) -> str:
    def fmt(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.2f}"

    header = (f"{'method':<24}{'accuracy':>9}{'img_auc':>9}{'px_auc':>9}{'iou':>7}"
              f"{'auto_thr':>10}{'fit_ms':>9}{'infer_ms':>10}  labels")
    lines = [header, "-" * len(header)]
    for m in report["methods"]:
        labels = " ".join(
            f"{r['image']}={r['label']}{'' if r['correct'] is None else ('✓' if r['correct'] else '✗')}"
            for r in m["results"]
        )
        lines.append(
            f"{m['method_id']:<24}{fmt(m['accuracy']):>9}{fmt(m['image_auroc']):>9}{fmt(m['pixel_auroc']):>9}"
            f"{fmt(m['mean_iou']):>7}{m['auto_threshold']:>10.3f}{m['fit_ms']:>9.1f}{m['mean_inference_ms']:>10.2f}  {labels}"
        )
    return "\n".join(lines)


def _error(message: str) -> int:
    print(json.dumps({"error": message}, ensure_ascii=False))
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Kizuki-Vision: compare anomaly detection methods")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated method ids (default: all)")
    parser.add_argument("--threshold", type=float, default=None, help="Override auto threshold for all methods")
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--calibration", choices=CALIBRATION_STRATEGIES, default="loo",
                        help="Auto-threshold calibration: held-out (loo) or in-sample")
    parser.add_argument("--gt-dir", default=None,
                        help="Ground-truth masks (default: <test-dir>/../ground_truth if it exists)")
    parser.add_argument("--format", choices=["json", "table"], default="json")
    args = parser.parse_args()

    train = load_folder(args.train_dir, args.size)
    if not train:
        return _error(f"No training images in: {args.train_dir}")
    tests = load_folder(args.test_dir, args.size)
    if not tests:
        return _error(f"No test images in: {args.test_dir}")

    gt_dir = args.gt_dir or str(Path(args.test_dir).parent / "ground_truth")
    masks = load_masks(gt_dir, args.size)

    method_ids = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    try:
        report = compare_methods(
            np.stack([img for _, img in train]), tests,
            method_ids=method_ids, threshold=args.threshold, min_area=args.min_area,
            calibration=args.calibration, masks=masks,
        )
    except ValueError as exc:
        return _error(str(exc))

    print(format_table(report) if args.format == "table" else json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
