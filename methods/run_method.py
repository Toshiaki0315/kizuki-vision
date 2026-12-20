from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
from PIL import Image

from methods.base import CALIBRATION_STRATEGIES
from methods.registry import discover_methods, list_method_metadata

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


Size = Union[int, Tuple[int, int]]


def resize_to(size: Size) -> Tuple[int, int]:
    """PIL ``(width, height)`` for a square ``size`` or an explicit ``(width, height)``."""
    return (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))


def load_image(path: str, size: Size = 64) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(resize_to(size))
    return np.asarray(img, dtype=float) / 255.0


def load_folder(folder: str, size: Size = 64) -> List[Tuple[str, np.ndarray]]:
    """Load every image in ``folder`` (sorted by file name) as ``(name, image)`` pairs."""
    root = Path(folder)
    if not root.is_dir():
        return []
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [(p.name, load_image(str(p), size)) for p in paths]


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
