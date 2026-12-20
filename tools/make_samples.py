"""Generate harder synthetic inspection datasets that separate the detection methods.

Each dataset stresses a different property:

* ``基板配線`` (PCB-Trace): aligned structure (traces / pads, +-1 px jitter).
  Bridge and missing-pad defects reuse normal colors, so global color
  statistics cannot see them.
* ``金属キズ`` (Metal-Scratch): random brushed-metal texture (not pixel aligned)
  with thin, low-contrast scratch / dent / stain defects.
* ``織物`` (Fabric-Weave): periodic weave with random phase; a broken thread
  only disturbs the periodicity.

All images get random lighting gain + gradient and sensor noise. Defects are
placed at random positions and touch only the pixels of their ground-truth
mask, which is saved to ``ground_truth/``.

Datasets are written to Japanese folder names (``FOLDER_NAMES``, e.g.
``samples/基板配線``); ``--datasets`` takes the English ids.

Usage:
    python -m tools.make_samples --out samples [--datasets PCB-Trace,Fabric-Weave]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

SIZE = 64
Ctx = Dict[str, object]
DefectFn = Callable[[np.ndarray, Ctx, np.random.Generator], Tuple[np.ndarray, np.ndarray]]

_YY, _XX = np.mgrid[0:SIZE, 0:SIZE]


# --- shape helpers ----------------------------------------------------------

def _disk(cy: float, cx: float, r: float) -> np.ndarray:
    return (_YY - cy) ** 2 + (_XX - cx) ** 2 <= r * r


def _ellipse(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    return ((_YY - cy) / ry) ** 2 + ((_XX - cx) / rx) ** 2 <= 1.0


def _segment(y0: float, x0: float, y1: float, x1: float, half_width: float) -> np.ndarray:
    dy, dx = y1 - y0, x1 - x0
    t = np.clip(((_YY - y0) * dy + (_XX - x0) * dx) / (dy * dy + dx * dx), 0.0, 1.0)
    return np.hypot(_YY - (y0 + t * dy), _XX - (x0 + t * dx)) <= half_width


def _apply(base: np.ndarray, mask: np.ndarray, new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    out = base.copy()
    out[mask] = np.broadcast_to(new, base.shape)[mask]
    return out, mask


def _tint(base: np.ndarray, mask: np.ndarray, delta) -> Tuple[np.ndarray, np.ndarray]:
    return _apply(base, mask, base + np.asarray(delta, dtype=float))


# --- PCB-Trace --------------------------------------------------------------

_BOARD = np.array([0.10, 0.35, 0.18])
_COPPER = np.array([0.78, 0.55, 0.25])
_TRACE_Y = (10, 22, 34)
_TRACE_H = 3
_PAD_X = (8, 22, 36, 50)
_PAD_Y = 48
_PAD = 6


def _pcb_texture(rng: np.random.Generator) -> Tuple[np.ndarray, Ctx]:
    dy, dx = (int(v) for v in rng.integers(-1, 2, size=2))
    img = np.broadcast_to(_BOARD, (SIZE, SIZE, 3)).copy()
    img += rng.normal(0, 0.006, (SIZE, SIZE, 1))  # solder-mask fibre
    for ty in _TRACE_Y:
        img[ty + dy: ty + dy + _TRACE_H, 4 + dx: 60 + dx] = _COPPER
    for px in _PAD_X:
        img[_PAD_Y + dy: _PAD_Y + dy + _PAD, px + dx: px + dx + _PAD] = _COPPER
    return img, {"dy": dy, "dx": dx}


def _pcb_bridge(base, ctx, rng):
    i = int(rng.integers(0, len(_TRACE_Y) - 1))
    x = int(rng.integers(8, 54)) + ctx["dx"]
    top = _TRACE_Y[i] + _TRACE_H + ctx["dy"]
    bottom = _TRACE_Y[i + 1] + ctx["dy"]
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[top:bottom, x: x + 3] = True
    return _apply(base, mask, _COPPER)


def _pcb_missing_pad(base, ctx, rng):
    px = _PAD_X[int(rng.integers(0, len(_PAD_X)))] + ctx["dx"]
    py = _PAD_Y + ctx["dy"]
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[py: py + _PAD, px: px + _PAD] = True
    return _apply(base, mask, _BOARD)


def _pcb_particle(base, ctx, rng):
    cy, cx = rng.uniform(6, SIZE - 6, size=2)
    return _apply(base, _disk(cy, cx, 3.0), np.array([0.22, 0.20, 0.18]))


# --- Metal-Scratch ----------------------------------------------------------

_STEEL = np.array([0.60, 0.62, 0.65])


def _metal_texture(rng: np.random.Generator) -> Tuple[np.ndarray, Ctx]:
    rows = gaussian_filter1d(rng.normal(0, 0.03, SIZE), 1.0)[:, None]
    hair = uniform_filter1d(rng.normal(0, 0.03, (SIZE, SIZE)), size=9, axis=1)
    return _STEEL + (rows + hair)[..., None], {}


def _metal_scratch(base, ctx, rng):
    angle = np.deg2rad(rng.choice([1, -1]) * rng.uniform(25, 65))
    length = rng.uniform(24, 32)
    cy, cx = rng.uniform(18, SIZE - 18, size=2)
    oy, ox = np.sin(angle) * length / 2, np.cos(angle) * length / 2
    mask = _segment(cy - oy, cx - ox, cy + oy, cx + ox, half_width=0.8)
    return _tint(base, mask, 0.07)


def _metal_dent(base, ctx, rng):
    cy, cx = rng.uniform(8, SIZE - 8, size=2)
    mask = _disk(cy, cx, 4.0)
    depth = -0.10 * np.exp(-((_YY - cy) ** 2 + (_XX - cx) ** 2) / (2 * 2.5 ** 2))
    return _apply(base, mask, base + depth[..., None])


def _metal_stain(base, ctx, rng):
    cy, cx = rng.uniform(8, SIZE - 8, size=2)
    return _tint(base, _ellipse(cy, cx, 4.0, 6.0), [0.04, 0.015, -0.035])


# --- Fabric-Weave -----------------------------------------------------------

_CLOTH = np.array([0.76, 0.68, 0.54])
_PERIOD = 6.0


def _fabric_texture(rng: np.random.Generator) -> Tuple[np.ndarray, Ctx]:
    py, px = rng.uniform(0, _PERIOD, size=2)
    sx = np.sin(2 * np.pi * (_XX + px) / _PERIOD)
    sy = np.sin(2 * np.pi * (_YY + py) / _PERIOD)
    weave = 0.10 * sx * sy + 0.04 * sx + rng.normal(0, 0.01, (SIZE, SIZE))
    return _CLOTH + weave[..., None], {}


def _fabric_broken_thread(base, ctx, rng):
    y = int(rng.integers(6, SIZE - 8))
    x = int(rng.integers(6, SIZE - 26))
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[y: y + 2, x: x + 20] = True
    return _apply(base, mask, base[mask].mean(axis=0))


def _fabric_hole(base, ctx, rng):
    cy, cx = rng.uniform(6, SIZE - 6, size=2)
    return _apply(base, _disk(cy, cx, 3.0), np.array([0.08, 0.07, 0.06]))


def _fabric_stain(base, ctx, rng):
    cy, cx = rng.uniform(8, SIZE - 8, size=2)
    return _tint(base, _ellipse(cy, cx, 5.0, 6.0), [-0.06, -0.06, -0.04])


# --- catalogue / rendering --------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    texture: Callable[[np.random.Generator], Tuple[np.ndarray, Ctx]]
    defects: Dict[str, DefectFn]


DATASETS: Dict[str, DatasetSpec] = {
    "PCB-Trace": DatasetSpec(_pcb_texture, {
        "bridge": _pcb_bridge, "missing_pad": _pcb_missing_pad, "particle": _pcb_particle,
    }),
    "Metal-Scratch": DatasetSpec(_metal_texture, {
        "scratch": _metal_scratch, "dent": _metal_dent, "stain": _metal_stain,
    }),
    "Fabric-Weave": DatasetSpec(_fabric_texture, {
        "broken_thread": _fabric_broken_thread, "hole": _fabric_hole, "stain": _fabric_stain,
    }),
}


# Output folder per dataset id (NFC, so the bytes match on every OS and in git).
FOLDER_NAMES: Dict[str, str] = {
    "PCB-Trace": "基板配線",
    "Metal-Scratch": "金属キズ",
    "Fabric-Weave": "織物",
}


def _finish(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lighting gain + gradient and sensor noise; purely per-pixel, then 8-bit."""
    gain = rng.uniform(0.95, 1.05)
    theta = rng.uniform(0, 2 * np.pi)
    slope = rng.uniform(0.0, 0.06)
    grad = 1.0 + slope * (np.cos(theta) * (_XX / SIZE - 0.5) + np.sin(theta) * (_YY / SIZE - 0.5))
    noise = rng.normal(0, 0.008, base.shape)
    img = base * (gain * grad)[..., None] + noise
    return np.round(np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def render_sample(dataset: str, seed: int, defect: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Render one ``(uint8 RGB image, bool defect mask)``.

    The same ``seed`` with and without ``defect`` gives identical pixels
    outside the mask (texture, lighting and noise use their own streams).
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset} (choose from {list(DATASETS)})")
    spec = DATASETS[dataset]
    if defect is not None and defect not in spec.defects:
        raise ValueError(f"Unknown defect for {dataset}: {defect} (choose from {list(spec.defects)})")

    ds_index = list(DATASETS).index(dataset)
    rng_tex, rng_def, rng_fin = (
        np.random.default_rng(s) for s in np.random.SeedSequence([ds_index, seed]).spawn(3)
    )
    base, ctx = spec.texture(rng_tex)
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    if defect is not None:
        base, mask = spec.defects[defect](base, ctx, rng_def)
    return _finish(base, rng_fin), mask


def generate_dataset(
    dataset: str, seed: int = 0, n_train: int = 10, n_test_ok: int = 4, n_per_defect: int = 2,
) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    offset = seed * 10_000
    train = [(f"ok_{i:02d}.png", render_sample(dataset, offset + i)[0]) for i in range(n_train)]
    test = [(f"ok_{i:02d}.png", render_sample(dataset, offset + 5_000 + i)[0]) for i in range(n_test_ok)]
    masks = []
    k = 0
    for defect in DATASETS[dataset].defects:
        for j in range(n_per_defect):
            img, mask = render_sample(dataset, offset + 7_000 + k, defect)
            name = f"ng_{defect}_{j:02d}.png"
            test.append((name, img))
            masks.append((name, mask))
            k += 1
    return {"train": train, "test": test, "masks": masks}


def write_dataset(root: Path, folder: str, data: Dict[str, List[Tuple[str, np.ndarray]]]) -> Path:
    out = Path(root) / folder
    for sub, key in (("train", "train"), ("test", "test"), ("ground_truth", "masks")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for name, arr in data[key]:
            if arr.dtype == bool:
                arr = arr.astype(np.uint8) * 255
            Image.fromarray(arr).save(out / sub / name)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate harder synthetic Kizuki-Vision samples")
    parser.add_argument("--out", default="samples")
    parser.add_argument("--datasets", default="all", help="Comma-separated names or 'all'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=10)
    parser.add_argument("--n-test-ok", type=int, default=4)
    parser.add_argument("--n-per-defect", type=int, default=2)
    args = parser.parse_args()

    names = list(DATASETS) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in names if d not in DATASETS]
    if unknown:
        print(json.dumps({"error": f"Unknown dataset: {', '.join(unknown)}"}))
        return 1
    for name in names:
        data = generate_dataset(name, args.seed, args.n_train, args.n_test_ok, args.n_per_defect)
        print(write_dataset(Path(args.out), FOLDER_NAMES[name], data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
