"""Run every method once on a dataset through the engine: is the engine complete?

Used after building the app's engine bundle (scripts/bundle_engine.sh), where
unused parts of the packages are removed: a part removed by mistake shows up
here as a failing method instead of in the hands of a user.

    python -m methods.self_test samples/基板配線 [--methods padim_lite,pca_patch]

Prints one JSON line ``{"ok", "methods", "failed": {method: error}}`` and exits
with 1 when a method fails or sends a map that does not decode.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np


def _map_values(encoded: str) -> np.ndarray:
    """Decode an anomaly map as sent to the GUI (little-endian uint16, 0..65535 = 0..1)."""
    return np.frombuffer(base64.b64decode(encoded), dtype="<u2").astype(np.float64) / 65535.0


def check(dataset: str, methods: Optional[Sequence[str]] = None, size: int = 64) -> Dict[str, str]:
    """Every method's error (empty when all run and send a map for every test image)."""
    from methods import gui_server as gs
    from methods.registry import discover_methods

    state = gs.EngineState()
    failed: Dict[str, str] = {}
    for mid in methods or list(discover_methods()):
        try:
            r = gs.handle({"id": 1, "cmd": "analyze_all", "method": mid, "dataset": dataset, "size": size}, state)
            if not r.get("ok"):
                failed[mid] = str(r.get("error"))
                continue
            images = r["result"]["images"]
            if not images:
                failed[mid] = "no test images"
                continue
            for im in images:
                if _map_values(im["anomaly_map"]).size == 0:
                    failed[mid] = f"empty anomaly map for {im['image']}"
                    break
        except Exception as exc:  # a missing module or library surfaces here
            failed[mid] = f"{type(exc).__name__}: {exc}"
    return failed


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset")
    p.add_argument("--methods", default="", help="comma-separated method ids (default: all)")
    p.add_argument("--size", type=int, default=64)
    args = p.parse_args(argv)
    methods = [m for m in args.methods.split(",") if m] or None
    from methods.registry import discover_methods

    count = len(methods) if methods else len(discover_methods())
    failed = check(args.dataset, methods, args.size)
    print(json.dumps({"ok": not failed, "methods": count, "failed": failed}, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
