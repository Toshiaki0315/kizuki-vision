"""JSON-lines engine server for the Tauri GUI.

The Rust backend starts ``python -m methods.gui_server`` once and sends one JSON
request per line on stdin; each answer is one JSON line on stdout::

    {"id": 1, "cmd": "analyze_all", "method": "padim_lite", "dataset": "samples/PCB-Trace"}
    {"id": 1, "ok": true, "result": {...}}

Fitted detectors are cached per (method, dataset, size, calibration), so moving
the GUI's sliders never re-trains anything: the GUI receives the raw anomaly
maps plus the held-out calibration maps and thresholds them itself.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Tuple

import numpy as np
from PIL import Image

from methods.base import CALIBRATION_STRATEGIES
from methods.compare import expected_label, load_masks
from methods.registry import discover_methods, list_method_metadata
from methods.run_method import IMAGE_EXTS, load_folder

DEFAULT_SIZE = 64
DECIMALS = 4


@dataclass
class EngineState:
    detectors: Dict[Tuple[str, str, int, str], Any] = field(default_factory=dict)
    fit_ms: Dict[Tuple[str, str, int, str], float] = field(default_factory=dict)


class RequestError(ValueError):
    """A request the engine cannot serve; reported back as ``ok: false``."""


# --- encoding helpers --------------------------------------------------------

def _map_to_list(amap: np.ndarray) -> List[float]:
    return np.round(np.asarray(amap, dtype=float), DECIMALS).ravel().tolist()


def _png_base64(image: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --- datasets ------------------------------------------------------------------

def _dataset_dir(path: str) -> Path:
    root = Path(path)
    if not (root / "train").is_dir() or not (root / "test").is_dir():
        raise RequestError(f"Not a dataset (needs train/ and test/): {path}")
    return root


def _image_names(folder: Path) -> List[str]:
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _is_dataset(path: Path) -> bool:
    return (path / "train").is_dir() and (path / "test").is_dir()


def describe_dataset(d: Path) -> Dict[str, Any]:
    return {
        "name": d.name,
        "path": str(d),
        "train_count": len(_image_names(d / "train")),
        "has_ground_truth": (d / "ground_truth").is_dir(),
        "test": [{"name": n, "expected": expected_label(n)} for n in _image_names(d / "test")],
    }


def list_datasets(root: str) -> List[Dict[str, Any]]:
    base = Path(root)
    if not base.is_dir():
        raise RequestError(f"Dataset root not found: {root}")
    return [describe_dataset(d) for d in sorted(p for p in base.iterdir() if _is_dataset(p))]


def open_folder(path: str) -> List[Dict[str, Any]]:
    """A dataset folder itself, or every dataset directly inside ``path``."""
    folder = Path(path)
    if not folder.is_dir():
        raise RequestError(f"Folder not found: {path}")
    found = [describe_dataset(folder)] if _is_dataset(folder) else list_datasets(path)
    if not found:
        raise RequestError(f"No dataset in {path}: a dataset folder needs train/ and test/ subfolders")
    return found


# --- fitting / analysis ------------------------------------------------------

def _params(req: Dict[str, Any]) -> Tuple[str, Path, int, str]:
    method = req.get("method")
    if method not in discover_methods():
        raise RequestError(f"Unknown method: {method}")
    size = int(req.get("size", DEFAULT_SIZE))
    calibration = req.get("calibration", "loo")
    if calibration not in CALIBRATION_STRATEGIES:
        raise RequestError(f"Unknown calibration strategy: {calibration}")
    return method, _dataset_dir(str(req.get("dataset", ""))), size, calibration


def _fit(state: EngineState, req: Dict[str, Any]) -> Dict[str, Any]:
    method, root, size, calibration = _params(req)
    key = (method, str(root.resolve()), size, calibration)
    cached = key in state.detectors
    if not cached:
        train = load_folder(str(root / "train"), size)
        if not train:
            raise RequestError(f"No training images in: {root / 'train'}")
        t0 = time.perf_counter()
        det = discover_methods()[method]().fit_calibrate(np.stack([im for _, im in train]), strategy=calibration)
        state.fit_ms[key] = round((time.perf_counter() - t0) * 1000.0, 2)
        state.detectors[key] = det
    det = state.detectors[key]
    return {
        "method": method,
        "width": size,
        "height": size,
        "auto_threshold": det.auto_threshold_,
        "calibration": det.calibration_,
        "calibration_maps": [_map_to_list(m) for m in det.calibration_maps_],
        "fit_ms": state.fit_ms[key],
        "cached": cached,
    }


def _source_aspect(folder: Path) -> float:
    """Width / height of the first image, so the GUI can undo the square resize when drawing."""
    names = _image_names(folder)
    if not names:
        return 1.0
    with Image.open(folder / names[0]) as im:
        return round(im.width / im.height, 6)


def _analyze_all(state: EngineState, req: Dict[str, Any]) -> Dict[str, Any]:
    fit = _fit(state, req)
    method, root, size, calibration = _params(req)
    det = state.detectors[(method, str(root.resolve()), size, calibration)]
    masks = load_masks(str(root / "ground_truth"), size)
    images = []
    for name, img in load_folder(str(root / "test"), size):
        t0 = time.perf_counter()
        amap = det.anomaly_map(img)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gt = masks.get(name)
        images.append({
            "image": name,
            "expected": expected_label(name),
            "input_png": _png_base64(img),
            "anomaly_map": _map_to_list(amap),
            "gt_mask": None if gt is None else gt.astype(int).ravel().tolist(),
            "inference_ms": infer_ms,
        })
    return {"fit": fit, "images": images, "aspect": _source_aspect(root / "test")}


COMMANDS = {
    "ping": lambda state, req: {"engine": "kizuki-vision", "methods": len(discover_methods())},
    "list_methods": lambda state, req: list_method_metadata(),
    "list_datasets": lambda state, req: list_datasets(str(req.get("root", ""))),
    "open_folder": lambda state, req: open_folder(str(req.get("path", ""))),
    "fit": _fit,
    "analyze_all": _analyze_all,
}


def handle(req: Dict[str, Any], state: EngineState) -> Dict[str, Any]:
    rid = req.get("id")
    cmd = req.get("cmd")
    if cmd not in COMMANDS:
        return {"id": rid, "ok": False, "error": f"Unknown command: {cmd}"}
    try:
        return {"id": rid, "ok": True, "result": COMMANDS[cmd](state, req)}
    except (RequestError, ValueError, OSError) as exc:
        return {"id": rid, "ok": False, "error": str(exc)}


def serve(stdin: TextIO, stdout: TextIO, state: Optional[EngineState] = None) -> None:
    state = state or EngineState()
    for line in stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"id": None, "ok": False, "error": f"Invalid JSON request: {exc}"}
        else:
            resp = handle(req, state)
        stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        stdout.flush()


def main() -> int:  # pragma: no cover - exercised through the Tauri app
    serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
