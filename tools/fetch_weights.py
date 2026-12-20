"""Download the pretrained ResNet18 weights used by methods/patchcore_cnn.py.

Run by scripts/setup_python.sh. The file goes to the PyTorch cache
(``<torch hub dir>/checkpoints``), never into the repository.

Usage:
    python -m tools.fetch_weights
"""
from __future__ import annotations

import sys
from pathlib import Path

from torch.hub import download_url_to_file

from methods import patchcore_cnn


def fetch() -> Path:
    """Download the weights unless they are already there; returns their path."""
    target = patchcore_cnn.weights_path()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        # The file name's hash part is checked by PyTorch while downloading.
        download_url_to_file(patchcore_cnn.WEIGHTS_URL, str(target), hash_prefix="f37072fd", progress=True)
    return target


def main() -> int:
    try:
        path = fetch()
    except Exception as exc:  # network or disk problem: explain and fail
        print(f"学習済み重みをダウンロードできませんでした / could not download the weights: {exc}", file=sys.stderr)
        return 1
    print(f"学習済み重み / pretrained weights: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
