from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

from methods.base import CALIBRATION_STRATEGIES
from methods.registry import discover_methods, list_method_metadata

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
EXIF_ORIENTATION = 0x0112


Size = Union[int, Tuple[int, int]]


def resize_to(size: Size) -> Tuple[int, int]:
    """PIL ``(width, height)`` for a square ``size`` or an explicit ``(width, height)``."""
    return (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))


def image_files(folder: Union[str, Path]) -> List[Path]:
    """The images directly in ``folder``, sorted by name.

    Hidden files are not images: on external disks and network shares macOS
    leaves a ``._name.png`` next to ``name.png``.
    """
    return sorted(
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    )


def image_size(path: Union[str, Path]) -> Tuple[int, int]:
    """``(width, height)`` as the image is shown (EXIF orientation applied), without decoding it."""
    with Image.open(path) as img:
        turned = img.getexif().get(EXIF_ORIENTATION, 1) in (5, 6, 7, 8)
        return (img.height, img.width) if turned else (img.width, img.height)


def load_image(path: str, size: Size = 64) -> np.ndarray:
    """RGB in [0, 1] at ``size``, the way up it is shown (EXIF orientation applied)."""
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src)
        if img.mode == "I" or img.mode.startswith("I;16"):
            # 16-bit greyscale: convert("RGB") would cut every value above 255 to white.
            grey = Image.fromarray(np.asarray(img).astype(np.float32) / 65535.0)
            arr = np.clip(np.asarray(grey.resize(resize_to(size)), dtype=float), 0.0, 1.0)
            return np.repeat(arr[:, :, None], 3, axis=2)
        return np.asarray(img.convert("RGB").resize(resize_to(size)), dtype=float) / 255.0


def load_folder(folder: str, size: Size = 64) -> List[Tuple[str, np.ndarray]]:
    """Load every image in ``folder`` (sorted by file name) as ``(name, image)`` pairs."""
    root = Path(folder)
    if not root.is_dir():
        return []
    return [(p.name, load_image(str(p), size)) for p in image_files(root)]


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
