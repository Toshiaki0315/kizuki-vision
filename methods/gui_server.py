"""JSON-lines engine server for the Tauri GUI.

The Rust backend starts ``python -m methods.gui_server`` once and sends one JSON
request per line on stdin; each answer is one JSON line on stdout::

    {"id": 1, "cmd": "analyze_all", "method": "padim_lite", "dataset": "samples/基板配線"}
    {"id": 1, "ok": true, "result": {...}}

Fitted detectors are cached per (method, dataset, size, calibration, preprocessing,
excluded training images), so moving
the GUI's sliders never re-trains anything: the GUI receives the raw anomaly
maps plus the held-out calibration maps and thresholds them itself.

``size`` is the long side of the analysis image in pixels; the dataset's aspect
ratio is kept (a 320x240 dataset analyzed at 128 becomes 128x96). Maps travel
as base64 little-endian uint16 (0..65535 = score 0..1), masks as base64 uint8.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple, TypeVar

import numpy as np
from PIL import Image

from methods.base import CALIBRATION_STRATEGIES
from methods.compare import expected_label, load_masks, pair_masks, pixel_auroc
from methods.images import image_files, image_size, load_folder
from methods.preprocess import PREPROCESSING, apply as preprocess_image
from methods.registry import discover_methods, list_method_metadata

DEFAULT_SIZE = 64
MIN_SIZE, MAX_SIZE = 8, 512
ENCODING = {"map": "u16le-base64", "mask": "u8-base64"}

MAX_LOADED_DATASETS = 2  # decoded datasets kept in memory (one dataset at two sizes, say)
# Fitted detectors kept per engine process, least recently used dropped first: every
# method at two settings, while the settings search (every resolution x
# preprocessing) cannot pile up a hundred fits.
MAX_DETECTORS = 32
# Test images scored per call: bounds the memory CNN methods hold for features.
INFER_CHUNK = 64

Signature = Tuple[Tuple[str, str, int, int], ...]
# method, root, size, calibration, preprocess, excluded training images, file signature
DetectorKey = Tuple[str, str, int, str, str, Tuple[str, ...], Signature]


@dataclass
class LoadedDataset:
    """A dataset decoded once at one analysis shape and shared by every method."""
    signature: Signature
    width: int
    height: int
    aspect: float
    train: np.ndarray
    train_names: List[str]
    test: List[Tuple[str, np.ndarray]]
    input_png: Dict[str, str]
    masks: Dict[str, np.ndarray]
    gt_mask: Dict[str, str]


@dataclass
class EngineState:
    detectors: Dict[DetectorKey, Any] = field(default_factory=dict)
    fit_ms: Dict[DetectorKey, float] = field(default_factory=dict)
    images: Dict[Tuple[str, int, str], LoadedDataset] = field(default_factory=dict)


class RequestError(ValueError):
    """A request the engine cannot serve; reported back as ``ok: false``."""


K = TypeVar("K")
V = TypeVar("V")


def _keep_recent(cache: Dict[K, V], key: K, value: V, limit: int) -> None:
    """Store ``value`` as the most recently used entry (dicts keep insertion order), dropping the oldest over ``limit``."""
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > limit:
        cache.pop(next(iter(cache)))


# --- encoding helpers --------------------------------------------------------

def _map_b64(amap: np.ndarray) -> str:
    q = np.round(np.clip(np.nan_to_num(np.asarray(amap, dtype=float)), 0.0, 1.0) * 65535).astype("<u2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def _mask_b64(mask: np.ndarray) -> str:
    return base64.b64encode(np.asarray(mask, dtype=np.uint8).tobytes()).decode("ascii")


def analysis_shape(aspect: float, size: int) -> Tuple[int, int]:
    """``(width, height)`` with ``size`` pixels on the long side and the given width / height ratio."""
    if aspect >= 1:
        return size, max(MIN_SIZE, round(size / aspect))
    return max(MIN_SIZE, round(size * aspect)), size


def _png_base64(image: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --- datasets ------------------------------------------------------------------

def _image_names(folder: Path) -> List[str]:
    return [p.name for p in image_files(folder)]


def _is_dataset(path: Path) -> bool:
    return (path / "train").is_dir() and (path / "test").is_dir()


def _dataset_dir(path: str) -> Path:
    root = Path(path)
    if not _is_dataset(root):
        raise RequestError(f"Not a dataset (needs train/ and test/): {path}")
    return root


def describe_dataset(d: Path) -> Dict[str, Any]:
    test = _image_names(d / "test")
    masks = _image_names(d / "ground_truth") if (d / "ground_truth").is_dir() else []
    return {
        "name": d.name,
        "path": str(d),
        "train_count": len(_image_names(d / "train")),
        "has_ground_truth": (d / "ground_truth").is_dir(),
        # Masks no test image has the name of: they are not used, and the GUI says so.
        "unmatched_masks": pair_masks(test, masks)[1],
        "test": [{"name": n, "expected": expected_label(n)} for n in test],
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

def _params(req: Dict[str, Any]) -> Tuple[str, Path, int, str, str]:
    method = req.get("method")
    if method not in discover_methods():
        raise RequestError(f"Unknown method: {method}")
    root, size, preprocess = _dataset_params(req)
    calibration = req.get("calibration", "loo")
    if calibration not in CALIBRATION_STRATEGIES:
        raise RequestError(f"Unknown calibration strategy: {calibration}")
    return method, root, size, calibration, preprocess


def _dataset_params(req: Dict[str, Any]) -> Tuple[Path, int, str]:
    """Dataset folder, analysis size and preprocessing of a request."""
    try:
        size = int(req.get("size", DEFAULT_SIZE))
    except (TypeError, ValueError):
        raise RequestError(f"Unsupported size: {req.get('size')!r}") from None
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise RequestError(f"Unsupported size: {size} (choose {MIN_SIZE}..{MAX_SIZE})")
    preprocess = req.get("preprocess", "none")
    if preprocess not in PREPROCESSING:
        raise RequestError(f"Unknown preprocess: {preprocess!r} (choose {', '.join(PREPROCESSING)})")
    return _dataset_dir(str(req.get("dataset", ""))), size, preprocess


def _signature(root: Path) -> Signature:
    """Name, mtime and size of every image, so edited datasets are reloaded."""
    out = []
    for sub in ("train", "test", "ground_truth"):
        if not (root / sub).is_dir():
            continue
        for name in _image_names(root / sub):
            st = (root / sub / name).stat()
            out.append((sub, name, st.st_mtime_ns, st.st_size))
    return tuple(out)


def _source_aspect(root: Path) -> float:
    """Width / height of the dataset's first test (else training) image."""
    for folder in (root / "test", root / "train"):
        names = _image_names(folder)
        if names:
            width, height = image_size(folder / names[0])
            return round(width / height, 6)
    return 1.0


def _load(state: EngineState, root: Path, size: int, preprocess: str = "none") -> LoadedDataset:
    """The dataset as the methods see it: from the cache unless its files changed."""
    key = (str(root.resolve()), size, preprocess)
    signature = _signature(root)
    loaded = state.images.get(key)
    if loaded is None or loaded.signature != signature:
        loaded = _read_dataset(root, size, preprocess, signature)
    _keep_recent(state.images, key, loaded, MAX_LOADED_DATASETS)
    return loaded


def load_dataset(path: str, size: int, preprocess: str = "none") -> LoadedDataset:
    """The dataset folder ``path`` as the GUI's analyses see it (for the tools)."""
    return _load(EngineState(), _dataset_dir(path), size, preprocess)


def _read_dataset(root: Path, size: int, preprocess: str, signature: Signature) -> LoadedDataset:
    aspect = _source_aspect(root)
    width, height = analysis_shape(aspect, size)
    train = load_folder(str(root / "train"), (width, height))
    if not train:
        raise RequestError(f"No training images in: {root / 'train'}")
    test = load_folder(str(root / "test"), (width, height))
    masks = load_masks(str(root / "ground_truth"), (width, height), [name for name, _ in test])
    if preprocess != "none":
        # Ground-truth masks move with their image; the GUI shows the preprocessed images.
        train = [(name, preprocess_image(preprocess, img)[0]) for name, img in train]
        moved = []
        for name, img in test:
            img, mask = preprocess_image(preprocess, img, masks.get(name))
            moved.append((name, img))
            if mask is not None:
                masks[name] = mask
        test = moved
    return LoadedDataset(
        signature=signature, width=width, height=height, aspect=aspect,
        train=np.stack([im for _, im in train]),
        train_names=[name for name, _ in train],
        test=test,
        input_png={name: _png_base64(img) for name, img in test},
        masks=masks,
        gt_mask={name: _mask_b64(m) for name, m in masks.items()},
    )


def _exclusions(req: Dict[str, Any], data: LoadedDataset) -> Tuple[str, ...]:
    """Training images to leave out of the fit: sorted, unknown names dropped."""
    names = req.get("exclude", [])
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise RequestError("exclude must be a list of training image names")
    excluded = tuple(sorted(set(names) & set(data.train_names)))
    if len(excluded) == len(data.train_names):
        raise RequestError("Cannot exclude every training image")
    return excluded


@dataclass
class Fit:
    """A fitted detector with the data it was fitted on, and how that went."""
    detector: Any
    data: LoadedDataset
    method: str
    #: Names of the training images in the fit, in the order of its calibration maps, and of the left-out ones.
    train_names: List[str]
    excluded: List[str]
    fit_ms: float
    cached: bool


def _fitted(state: EngineState, req: Dict[str, Any]) -> Fit:
    """The detector a request asks for: from the cache, or fitted now."""
    method, root, size, calibration, preprocess = _params(req)
    data = _load(state, root, size, preprocess)
    excluded = _exclusions(req, data)
    key = (method, str(root.resolve()), size, calibration, preprocess, excluded, data.signature)
    det = state.detectors.get(key)
    cached = det is not None
    if not cached:
        # Fits of files that changed since; fits with other exclusions stay.
        for old in [k for k in state.detectors if k[:6] == key[:6]]:
            state.detectors.pop(old)
        kept = [i for i, name in enumerate(data.train_names) if name not in excluded]
        t0 = time.perf_counter()
        det = discover_methods()[method]().fit_calibrate(data.train[kept], strategy=calibration)
        state.fit_ms[key] = round((time.perf_counter() - t0) * 1000.0, 2)
    _keep_recent(state.detectors, key, det, MAX_DETECTORS)
    for old in state.fit_ms.keys() - state.detectors.keys():
        state.fit_ms.pop(old)
    return Fit(
        detector=det, data=data, method=method,
        train_names=[n for n in data.train_names if n not in excluded], excluded=list(excluded),
        fit_ms=state.fit_ms[key], cached=cached,
    )


def _fit_response(fit: Fit) -> Dict[str, Any]:
    det, data = fit.detector, fit.data
    left_out = [img for name, img in zip(data.train_names, data.train) if name in fit.excluded]
    return {
        "method": fit.method,
        "width": data.width,
        "height": data.height,
        "auto_threshold": det.auto_threshold_,
        "calibration": det.calibration_,
        "calibration_maps": [_map_b64(m) for m in det.calibration_maps_],
        # Names of the training images behind `calibration_maps`, in the same order.
        "train_names": fit.train_names,
        # Left-out training images, scored by this model (which never saw them).
        "excluded": fit.excluded,
        "excluded_maps": [_map_b64(m) for m in _in_chunks(det.anomaly_maps, left_out)],
        "fit_ms": fit.fit_ms,
        "cached": fit.cached,
        # How the CNN methods narrow their defect regions (methods/refine.py); None for the others.
        "refine": getattr(det, "refine_", None),
    }


def _fit(state: EngineState, req: Dict[str, Any]) -> Dict[str, Any]:
    return _fit_response(_fitted(state, req))


def _in_chunks(run: Callable[..., List[Any]], images: Sequence[np.ndarray], *aligned: Sequence[Any]) -> List[Any]:
    """``run(images, *aligned)`` over at most INFER_CHUNK images at a time.

    CNN methods keep the features of every image they are given until the maps
    are done (about 1.5 MB an image at their input size), so one call for a
    large test folder could run out of memory; chunks of INFER_CHUNK still
    batch well on the GPU.
    """
    out: List[Any] = []
    for start in range(0, len(images), INFER_CHUNK):
        part = slice(start, start + INFER_CHUNK)
        out.extend(run(np.stack(images[part]), *(a[part] for a in aligned)))
    return out


def _mean_png(fit: Fit) -> str:
    """PNG of the average of the training images in the fit."""
    used = set(fit.train_names)
    return _png_base64(np.mean(fit.data.train[[i for i, n in enumerate(fit.data.train_names) if n in used]], axis=0))


def _nearest(fit: Fit, images: Sequence[np.ndarray], maps: Sequence[np.ndarray]) -> List[Optional[Dict[str, Any]]]:
    """``nearest_normal`` of every image, with the training image's name for its index."""
    if fit.detector.COMPARES != "nearest":
        return [None] * len(images)
    found = _in_chunks(fit.detector.nearest_normal, images, maps)
    return [
        None if n is None else {"image": fit.train_names[n["index"]], "box": n["box"], "at": n["at"]} for n in found
    ]


def _analyze_all(state: EngineState, req: Dict[str, Any]) -> Dict[str, Any]:
    fit = _fitted(state, req)
    det, data = fit.detector, fit.data
    fit_response = _fit_response(fit)
    names, tests = [name for name, _ in data.test], [img for _, img in data.test]
    t0 = time.perf_counter()
    maps = _in_chunks(det.anomaly_maps, tests)
    focus = _in_chunks(det.focus_masks, tests, maps)
    infer_ms = round((time.perf_counter() - t0) * 1000.0 / max(len(maps), 1), 2)
    nearest = _nearest(fit, tests, maps)
    compared = {n["image"] for n in nearest if n is not None}
    return {
        "fit": fit_response,
        "images": [
            {
                "image": name,
                "expected": expected_label(name),
                "input_png": data.input_png[name],
                "anomaly_map": _map_b64(amap),
                "gt_mask": data.gt_mask.get(name),
                # Pixels each defect region narrows to (methods/refine.py); None: shown as found.
                "focus_mask": None if fmask is None else _mask_b64(fmask),
                # The normal image its most anomalous place was compared with; None: none in particular.
                "nearest": near,
                "inference_ms": infer_ms,
            }
            for name, amap, fmask, near in zip(names, maps, focus, nearest)
        ],
        "aspect": data.aspect,
        "encoding": ENCODING,
        "compares": det.COMPARES,  # see VisualAnomalyDetectorBase.COMPARES
        # What the normal images look like on average, for methods that compare place by place.
        "mean_png": _mean_png(fit) if det.COMPARES == "position" else None,
        "normal_png": {
            name: _png_base64(img) for name, img in zip(data.train_names, data.train) if name in compared
        },
        # Threshold-free, so computed once here with the same function as `make compare`.
        "pixel_auroc": pixel_auroc(list(zip(names, maps)), data.masks),
    }


def _train_images(state: EngineState, req: Dict[str, Any]) -> Dict[str, Any]:
    """The (resized, preprocessed) training images, in the order of a fit's ``calibration_maps``."""
    root, size, preprocess = _dataset_params(req)
    data = _load(state, root, size, preprocess)
    return {
        "images": [
            {"image": name, "input_png": _png_base64(img)} for name, img in zip(data.train_names, data.train)
        ]
    }


COMMANDS = {
    "ping": lambda state, req: {"engine": "kizuki-vision", "methods": len(discover_methods())},
    "list_methods": lambda state, req: list_method_metadata(),
    "list_datasets": lambda state, req: list_datasets(str(req.get("root", ""))),
    "open_folder": lambda state, req: open_folder(str(req.get("path", ""))),
    "fit": _fit,
    "analyze_all": _analyze_all,
    "train_images": _train_images,
}


def _describe(exc: Exception) -> str:
    """An unexpected exception with the engine's own line it came from, e.g. ``KeyError: 'x' (refine.py:12)``."""
    here = Path(__file__).resolve().parent
    own = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).resolve().parent == here]
    where = f" ({Path(own[-1].filename).name}:{own[-1].lineno})" if own else ""
    return f"{type(exc).__name__}: {exc}{where}"


def handle(req: Any, state: EngineState) -> Dict[str, Any]:
    """Answer one request. Whatever a command raises becomes ``ok: false``: the
    process, and the fitted detectors it caches, outlive a failed request."""
    if not isinstance(req, dict):
        return {"id": None, "ok": False, "error": "A request must be a JSON object"}
    rid = req.get("id")
    cmd = req.get("cmd")
    if cmd not in COMMANDS:
        return {"id": rid, "ok": False, "error": f"Unknown command: {cmd}"}
    try:
        return {"id": rid, "ok": True, "result": COMMANDS[cmd](state, req)}
    except (RequestError, ValueError, OSError) as exc:
        return {"id": rid, "ok": False, "error": str(exc)}
    except Exception as exc:  # e.g. PyTorch's RuntimeError, PIL's DecompressionBombError, MemoryError
        traceback.print_exc(file=sys.stderr)
        return {"id": rid, "ok": False, "error": _describe(exc)}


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
