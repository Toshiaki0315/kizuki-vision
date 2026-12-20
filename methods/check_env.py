"""Check that this Python can run the analysis engine (standard library only).

The GUI runs ``python -m methods.check_env`` before starting the engine. It must
not import the packages it checks for, since it runs exactly when they may be
missing. Prints one JSON object; exit code 0 when everything is present.

    {"ok": true, "python": "3.13.2", "min_python": "3.10",
     "python_too_old": false, "missing": []}

``missing`` lists pip package names, plus ``resnet18-weights`` when the pretrained
CNN weights (methods/patchcore_cnn.py) are not downloaded yet;
``scripts/setup_python.sh`` installs / downloads them.
"""
from __future__ import annotations

import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, Tuple

MIN_PYTHON = (3, 10)

# (pip package, import name) for every runtime dependency in methods/requirements.txt.
REQUIRED = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("pillow", "PIL"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
)

WEIGHTS_FILE = "resnet18-f37072fd.pth"  # same as methods/patchcore_cnn.py


def weights_path() -> Path:
    """Where PyTorch caches the weights (``torch.hub.get_dir()`` without importing torch)."""
    torch_home = os.environ.get("TORCH_HOME")
    if not torch_home:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        torch_home = os.path.join(cache, "torch")
    return Path(os.path.expanduser(torch_home)) / "hub" / "checkpoints" / WEIGHTS_FILE


def python_version() -> Tuple[int, int, int]:
    return tuple(sys.version_info[:3])  # type: ignore[return-value]


def check() -> Dict[str, Any]:
    version = python_version()
    too_old = version[:2] < MIN_PYTHON
    missing = [pkg for pkg, module in REQUIRED if find_spec(module) is None]
    if not weights_path().exists():
        missing.append("resnet18-weights")
    return {
        "ok": not too_old and not missing,
        "python": ".".join(map(str, version)),
        "min_python": ".".join(map(str, MIN_PYTHON)),
        "python_too_old": too_old,
        "missing": missing,
    }


def main() -> int:
    status = check()
    print(json.dumps(status))
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
