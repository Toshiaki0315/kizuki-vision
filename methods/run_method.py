"""Fit one method on a folder of normal images and judge one test image.

    python -m methods.run_method --method padim_lite \
        --train-dir samples/基板はんだ/train --test-image samples/基板はんだ/test/<image>
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from methods.base import CALIBRATION_STRATEGIES
from methods.images import load_folder, load_image
from methods.registry import discover_methods, list_method_metadata


def _error(message: str) -> int:
    print(json.dumps({"error": message}, ensure_ascii=False))
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Kizuki-Vision CLI")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--method", type=str)
    parser.add_argument("--train-dir", type=str)
    parser.add_argument("--test-image", type=str)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--calibration", choices=CALIBRATION_STRATEGIES, default="loo")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(list_method_metadata(), ensure_ascii=False, indent=2))
        return 0

    registry = discover_methods()
    if not args.method or args.method not in registry:
        return _error(f"Unknown method: {args.method}")

    train = load_folder(args.train_dir or "", args.size)
    if not train:
        return _error(f"No training images in: {args.train_dir}")
    train_imgs = np.stack([img for _, img in train])
    test_img = load_image(args.test_image, args.size)

    detector = registry[args.method]().fit_calibrate(
        train_imgs, strategy=args.calibration, min_area=args.min_area
    )
    result = detector.detect(test_img, score_threshold=args.threshold, min_defect_area=args.min_area)
    result["calibration"] = detector.calibration_
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
