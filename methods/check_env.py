"""Check that this Python can run the analysis engine (standard library only).

The GUI runs ``python -m methods.check_env`` before starting the engine. It must
not import the packages it checks for, since it runs exactly when they may be
missing. Prints one JSON object; exit code 0 when everything is present.

    {"ok": true, "python": "3.13.2", "min_python": "3.10",
     "python_too_old": false, "missing": []}

``missing`` lists pip package names; ``scripts/setup_python.sh`` installs them.
"""
from __future__ import annotations

import json
import sys
from importlib.util import find_spec
from typing import Any, Dict, Tuple

MIN_PYTHON = (3, 10)

# (pip package, import name) for every runtime dependency in methods/requirements.txt.
REQUIRED = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("pillow", "PIL"),
)


def python_version() -> Tuple[int, int, int]:
    return tuple(sys.version_info[:3])  # type: ignore[return-value]


def check() -> Dict[str, Any]:
    version = python_version()
    too_old = version[:2] < MIN_PYTHON
    missing = [pkg for pkg, module in REQUIRED if find_spec(module) is None]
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
