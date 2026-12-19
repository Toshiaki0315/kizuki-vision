"""Synthetic screw inspection dataset (320x240), modelled on a reference contact sheet
of pan-head Phillips screws photographed on a gray table.

Normal screws vary in pose like the reference: lying sideways at any angle
(head left or right), standing upright, or seen from the top. That makes the
set hard for the pixel-aligned methods on purpose: it shows where they stop
working.

Defect categories (each with several variants):

* ``burr``        burrs / flash sticking out of the thread or the head rim
* ``damage``      chipped head, crushed thread, bent shank, stripped recess
* ``rust``        rust patches or oil stains
* ``plating``     wrong colour / plating: brass, black oxide, blue zinc, iridescent
* ``wrong_type``  hex head, Torx recess, headless set screw, too long

Every defective image is rendered together with the normal screw of the same
seed; the ground-truth mask is exactly where the two differ (including the
shadow of a changed outline), so nothing outside the mask changes (pose,
lighting and sensor noise use their own random streams).

Usage:
    python -m tools.make_screws --out samples   # writes samples/Screw-Inspection
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift

from tools.make_samples import write_dataset

NAME = "Screw-Inspection"
W, H = 320, 240
DEFECTS = ("burr", "damage", "rust", "plating", "wrong_type")
DEFAULT_COUNTS = {"n_train": 100, "n_test_ok": 50, "n_per_defect": 30}

# Unscaled screw geometry in pixels.
HEAD_LEN, HEAD_R = 34.0, 33.0  # pan head: length along the axis, radius
SHANK_R, THREAD_DEPTH, PITCH, TIP = 16.0, 4.0, 10.5, 14.0

ZINC = (0.64, 0.67, 0.71)
PLATING = {"brass": (0.80, 0.62, 0.30), "black": (0.15, 0.15, 0.17), "blue": (0.52, 0.64, 0.88)}
RUST = np.array([0.50, 0.27, 0.12])
MASK_DIFF = 0.03  # clean-image difference that counts as a defect pixel

_YY, _XX = np.mgrid[0:H, 0:W].astype(float)

Burr = Tuple[str, float, float, float, float]  # (kind, position, side/angle, length, width)


@dataclass(frozen=True)
class Screw:
    pose: str  # side | upright | top
    cx: float
    cy: float
    theta: float
    scale: float
    head_right: bool
    recess_angle: float
    thread_phase: float
    shank_len: float
    bg_level: float
    bg_angle: float
    bg_slope: float
    gain: float
    # Defect-controlled fields (normal values by default).
    head: str = "pan"  # pan | hex | none
    recess: str = "phillips"  # phillips | torx | stripped
    color: Tuple[float, float, float] = ZINC
    iridescent: bool = False
    extra_len: float = 0.0
    bend: float = 0.0
    crush: Optional[Tuple[float, float]] = None  # shank fraction range
    chip: Optional[Tuple[float, float]] = None  # (rim angle, radius as fraction of head radius)
    burrs: Tuple[Burr, ...] = ()
    stain: Optional[Tuple[str, float]] = None  # (rust | oil, coverage of the screw)


def _streams(seed: int):
    return [np.random.default_rng(s) for s in np.random.SeedSequence([20261220, seed]).spawn(3)]


def screw_params(seed: int) -> Screw:
    """Pose, size and lighting of the normal screw for ``seed``."""
    rng = _streams(seed)[0]
    p = rng.random()
    head_right = False
    if p < 0.55:
        pose = "side"
        theta = np.radians(rng.uniform(-30, 30))
        head_right = bool(rng.random() < 0.4)
        if head_right:
            theta += np.pi
        scale = rng.uniform(1.05, 1.3)
    elif p < 0.72:
        pose = "upright"
        theta = -np.pi / 2 + np.radians(rng.uniform(-12, 12))
        scale = rng.uniform(0.95, 1.1)
    else:
        pose = "top"
        theta = 0.0
        scale = rng.uniform(1.4, 1.85)
    return Screw(
        pose=pose,
        cx=W / 2 + rng.uniform(-20, 20),
        cy=H / 2 + rng.uniform(-10, 10),
        theta=float(theta),
        scale=float(scale),
        head_right=head_right,
        recess_angle=float(rng.uniform(0, np.pi / 2)),
        thread_phase=float(rng.uniform(0, PITCH)),
        shank_len=float(rng.uniform(105, 122)),
        bg_level=float(rng.uniform(0.55, 0.66)),
        bg_angle=float(rng.uniform(0, 2 * np.pi)),
        bg_slope=float(rng.uniform(0, 0.08)),
        gain=float(rng.uniform(0.94, 1.06)),
    )


# --- defects ----------------------------------------------------------------

def _with_defect(s: Screw, defect: str, rng: np.random.Generator) -> Tuple[Screw, str]:
    top = s.pose == "top"
    if defect == "burr":
        kind = "rim" if top or rng.random() < 0.4 else "thread"
        n = int(rng.integers(1, 3 if kind == "rim" else 4))
        burrs = tuple(
            (
                kind,
                float(rng.uniform(0.12, 0.8)),
                float(rng.uniform(-np.pi, np.pi) if top else (rng.uniform(-1.1, 1.1) if kind == "rim" else rng.choice([-1.0, 1.0]))),
                float(rng.uniform(7, 14)),
                float(rng.uniform(2.5, 4.5)),
            )
            for _ in range(n)
        )
        return dataclasses.replace(s, burrs=burrs), kind
    if defect == "damage":
        variant = str(rng.choice(["chip", "stripped"] if top else ["chip", "crush", "bend", "stripped"]))
        if variant == "chip":
            angle = rng.uniform(-np.pi, np.pi) if top else rng.uniform(-1.2, 1.2)
            return dataclasses.replace(s, chip=(float(angle), float(rng.uniform(0.28, 0.42)))), variant
        if variant == "crush":
            start = rng.uniform(0.15, 0.55)
            return dataclasses.replace(s, crush=(float(start), float(start + rng.uniform(0.15, 0.3)))), variant
        if variant == "bend":
            return dataclasses.replace(s, bend=float(rng.uniform(10, 22) * rng.choice([-1, 1]))), variant
        return dataclasses.replace(s, recess="stripped"), variant
    if defect == "rust":
        variant = "rust" if rng.random() < 0.65 else "oil"
        coverage = rng.uniform(0.15, 0.7) if variant == "rust" else rng.uniform(0.1, 0.3)
        return dataclasses.replace(s, stain=(variant, float(coverage))), variant
    if defect == "plating":
        variant = str(rng.choice(["brass", "black", "blue", "iridescent"]))
        if variant == "iridescent":
            return dataclasses.replace(s, iridescent=True), variant
        return dataclasses.replace(s, color=PLATING[variant]), variant
    if defect == "wrong_type":
        variant = str(rng.choice(["hex", "torx"] if top else ["hex", "torx", "headless", "long"]))
        if variant == "hex":
            return dataclasses.replace(s, head="hex"), variant
        if variant == "torx":
            return dataclasses.replace(s, recess="torx"), variant
        if variant == "headless":
            return dataclasses.replace(s, head="none"), variant
        return dataclasses.replace(s, extra_len=float(rng.uniform(30, 45))), variant
    raise ValueError(f"Unknown defect: {defect} (choose from {list(DEFECTS)})")


def defect_variant(seed: int, defect: str) -> str:
    """Which variant of ``defect`` the image for ``seed`` shows."""
    return _with_defect(screw_params(seed), defect, _streams(seed)[1])[1]


# --- geometry -----------------------------------------------------------------

def _tri(x: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * np.abs(x % 1.0 - 0.5)


def _recess(gx: np.ndarray, gy: np.ndarray, kind: str, k: float) -> np.ndarray:
    gx, gy = gx / k, gy / k
    rho = np.hypot(gx, gy)
    phi = np.arctan2(gy, gx)
    if kind == "torx":
        return rho < 8.5 + 2.8 * np.cos(6 * phi)
    if kind == "stripped":
        return (rho < 9.5 + 1.5 * np.cos(4 * phi)) | ((np.abs(gx) < 6) & (np.abs(gy) < 13)) | ((np.abs(gy) < 6) & (np.abs(gx) < 13))
    return ((np.abs(gx) < 3.6) & (np.abs(gy) < 12)) | ((np.abs(gy) < 3.6) & (np.abs(gx) < 12)) | (rho < 5.5)


def _geometry(s: Screw) -> Dict[str, np.ndarray]:
    """Object mask plus diffuse / specular shading in screw-local coordinates."""
    x0 = (_XX - s.cx) / s.scale
    y0 = (_YY - s.cy) / s.scale
    shape = x0.shape
    diffuse = np.zeros(shape)
    spec = np.zeros(shape)
    obj = np.zeros(shape, dtype=bool)
    local: Dict[str, np.ndarray] = {}

    def paint(region: np.ndarray, d, sp):
        diffuse[region] = (d if np.isscalar(d) else d[region])
        spec[region] = (sp if np.isscalar(sp) else sp[region])
        obj[region] = True

    if s.pose == "top":
        rad = HEAD_R * 1.05
        d = np.hypot(x0, y0) / rad
        alpha = np.arctan2(y0, x0)
        if s.head == "hex":
            dirs = [s.recess_angle + k * np.pi / 3 for k in range(6)]
            proj = np.stack([x0 * np.cos(a) + y0 * np.sin(a) for a in dirs])
            head = proj.max(axis=0) <= rad * 0.9
            facet_shade = np.array([0.80, 0.66, 0.50, 0.40, 0.50, 0.66])[np.argmax(proj, axis=0)]
            shade = np.where(proj.max(axis=0) < rad * 0.6, 0.72, facet_shade)
            head_spec = 0.35 * np.exp(-((x0 / rad + 0.3) ** 2 + (y0 / rad + 0.3) ** 2) / 0.05)
        else:
            head = d <= 1.0
            nz = np.sqrt(np.clip(1 - d**2, 0, 1))
            shade = 0.30 + 0.55 * nz
            head_spec = np.exp(-(((x0 / rad + 0.35) / 0.25) ** 2 + ((y0 / rad + 0.35) / 0.25) ** 2))
        if s.chip is not None:
            angle, frac = s.chip
            cut = np.hypot(x0 - rad * np.cos(angle), y0 - rad * np.sin(angle)) < frac * rad
            edge = np.hypot(x0 - rad * np.cos(angle), y0 - rad * np.sin(angle)) < frac * rad + 2.5
            head &= ~cut
            shade = np.where(edge, shade * 0.55, shade)
        paint(head, shade, head_spec)
        ca, sa = np.cos(s.recess_angle), np.sin(s.recess_angle)
        gx, gy = x0 * ca + y0 * sa, -x0 * sa + y0 * ca
        if s.head != "hex":  # hex bolts have no recess
            rec = head & _recess(gx, gy, s.recess, 1.25)
            paint(rec, 0.16 + 0.10 * np.clip(gx / 15, -1, 1), 0.0)
        for _, _pos, angle, length, width in s.burrs:
            t = (d - 1.0) * rad / length
            dang = np.angle(np.exp(1j * (alpha - angle)))
            spike = (t >= -0.25) & (t <= 1) & (np.abs(dang) * rad <= width * (1 - t))
            paint(spike & ~head, 0.82, 0.25)
        local.update(u=x0, v=y0)
        return {"obj": obj, "diffuse": diffuse, "spec": spec, **local}

    c, sn = np.cos(s.theta), np.sin(s.theta)
    u = x0 * c + y0 * sn
    v = -x0 * sn + y0 * c
    a = -(HEAD_LEN + s.shank_len) / 2
    ub = a + HEAD_LEN
    ue = ub + s.shank_len + s.extra_len

    # Shank with helical thread.
    vv = v - s.bend * np.clip(u - ub, 0, None) ** 2 / s.shank_len**2
    ph = (u - ub + s.thread_phase) / PITCH
    edge_top = SHANK_R - THREAD_DEPTH + THREAD_DEPTH * _tri(ph)
    edge_bot = SHANK_R - THREAD_DEPTH + THREAD_DEPTH * _tri(ph + 0.5)
    ridge = 0.70 + 0.30 * np.cos(2 * np.pi * (ph + vv * 0.022))
    if s.crush is not None:
        c0, c1 = (ub + f * s.shank_len for f in s.crush)
        band = (u >= c0) & (u <= c1)
        flat = SHANK_R - THREAD_DEPTH * 0.8
        edge_top = np.where(band, flat, edge_top)
        edge_bot = np.where(band, flat, edge_bot)
        scuff = 0.78 + 0.1 * np.cos(u * 1.7) * np.cos(vv * 2.3)
        ridge = np.where(band, scuff, ridge)
    taper = 0.5 + 0.5 * np.clip((ue - u) / TIP, 0, 1)
    edge = np.where(vv >= 0, edge_top, edge_bot) * taper
    shank = (u >= ub - 0.5) & (u <= ue) & (np.abs(vv) <= edge)
    rr = np.clip(vv / SHANK_R, -1, 1)
    cyl = 0.40 + 0.48 * np.sqrt(1 - rr**2)
    shank_spec = np.exp(-(((rr + 0.42) / 0.16) ** 2)) * (0.6 + 0.4 * ridge)
    paint(shank, cyl * ridge, shank_spec)

    # Head.
    du = (u - ub) / HEAD_LEN
    dv = v / HEAD_R
    if s.head == "pan":
        head = (du <= 0) & (du >= -1) & (du**2 + dv**2 <= 1)
        nz = np.sqrt(np.clip(1 - du**2 - dv**2, 0, 1))
        shade = 0.30 + 0.55 * nz
        head_spec = np.exp(-(((du + 0.45) / 0.22) ** 2 + ((dv + 0.4) / 0.3) ** 2))
    elif s.head == "hex":
        head = (du <= 0) & (du >= -0.8) & (np.abs(dv) <= 0.92)
        shade = np.where(np.abs(dv) < 0.45, 0.80, np.where(dv < 0, 0.58, 0.40))
        head_spec = np.where((np.abs(dv) < 0.45) & (du < -0.2), 0.35, 0.0)
    else:
        head = np.zeros_like(obj)
        shade = head_spec = np.zeros(shape)
    if s.chip is not None and s.head == "pan":
        angle, frac = s.chip
        pu, pv = ub - HEAD_LEN * np.cos(angle), HEAD_R * np.sin(angle)
        dist = np.hypot(u - pu, v - pv)
        head &= dist >= frac * HEAD_R
        shade = np.where(dist < frac * HEAD_R + 2.5, shade * 0.55, shade)
    shade = np.where(du > -0.06, shade * 0.75, shade)  # bearing face
    paint(head, shade, head_spec)
    if s.head == "pan":
        u_r = ub - HEAD_LEN * 0.5
        fx, fy = (u - u_r) / 0.5, v
        ca, sa = np.cos(s.recess_angle), np.sin(s.recess_angle)
        gx, gy = fx * ca + fy * sa, -fx * sa + fy * ca
        rec = head & _recess(gx, gy, s.recess, 1.0)
        paint(rec, 0.16 + 0.10 * np.clip(gx / 15, -1, 1), 0.0)

    # Burrs: thin spikes on the thread crest or the head rim.
    for kind, pos, side, length, width in s.burrs:
        if kind == "thread":
            u0 = ub + pos * s.shank_len
            e_side = edge_top if side > 0 else edge_bot
            t = (side * vv - e_side * taper) / length
            spike = (t >= -0.3) & (t <= 1) & (np.abs(u - u0) <= width * (1 - t))
        else:
            rho = np.hypot(du * HEAD_LEN / HEAD_R, dv)
            ang = np.arctan2(dv, -du * HEAD_LEN / HEAD_R)
            t = (rho - 1.0) * HEAD_R / length
            spike = (t >= -0.25) & (t <= 1) & (np.abs(ang - side) * HEAD_R <= width * (1 - t)) & (du <= 0.05)
        paint(spike & ~head & ~shank, 0.82, 0.25)

    local.update(u=u, v=v)
    return {"obj": obj, "diffuse": diffuse, "spec": spec, **local}


def object_mask(s: Screw) -> np.ndarray:
    return _geometry(s)["obj"]


# --- rendering ----------------------------------------------------------------

def _background(s: Screw, obj: np.ndarray, texture: np.ndarray) -> np.ndarray:
    """Gray table with gradient, vignette, fine texture and the screw's soft shadow."""
    xn, yn = _XX / W - 0.5, _YY / H - 0.5
    grad = 1 + s.bg_slope * (np.cos(s.bg_angle) * xn + np.sin(s.bg_angle) * yn)
    vignette = 1 - 0.22 * (xn**2 + yn**2)
    level = s.bg_level * grad * vignette + texture
    shadow = nd_shift(gaussian_filter(obj.astype(float), 6 * s.scale), (8 * s.scale, 6 * s.scale), order=1)
    level = level * (1 - 0.3 * shadow)
    return np.stack([level, level, level * 1.02], axis=-1)


def _clean(s: Screw, texture: np.ndarray, rng_stain: Optional[np.random.Generator]) -> np.ndarray:
    g = _geometry(s)
    obj, diffuse, spec = g["obj"], g["diffuse"], g["spec"]
    background = _background(s, obj, texture)
    if s.iridescent:
        w = g["u"] / 15.0
        color = np.stack([0.80 + 0.10 * np.sin(w), 0.70 + 0.12 * np.sin(w + 2.1), 0.42 + 0.18 * np.sin(w + 4.2)], axis=-1)
    else:
        color = np.array(s.color)
    metal = color * (diffuse * 1.15 * s.gain)[..., None] + (spec * 0.55 * s.gain)[..., None]
    if s.stain is not None and rng_stain is not None:
        kind, coverage = s.stain
        field = gaussian_filter(rng_stain.normal(0, 1, (H, W)), 7 if kind == "rust" else 10)
        cut = np.quantile(field[obj], 1 - coverage) if obj.any() else np.inf
        blot = obj & (field >= cut)
        if kind == "rust":
            grain = 0.75 + 0.5 * gaussian_filter(rng_stain.random((H, W)), 0.8)
            rust = RUST * (diffuse * 1.25 * grain)[..., None] + (spec * 0.12)[..., None]
            metal = np.where(blot[..., None], rust, metal)
        else:
            metal = np.where(blot[..., None], metal * 0.45 + 0.04, metal)
    img = np.where(obj[..., None], metal, background)
    return gaussian_filter(np.clip(img, 0, 1), (0.8, 0.8, 0))


def render_sample(seed: int, defect: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Render ``(uint8 RGB image 240x320, bool defect mask)`` for ``seed``."""
    if defect is not None and defect not in DEFECTS:
        raise ValueError(f"Unknown defect: {defect} (choose from {list(DEFECTS)})")
    base = screw_params(seed)
    rng_bg = _streams(seed)[0]
    rng_def, rng_noise = _streams(seed)[1:]
    for _ in range(4):  # keep the background texture stream independent of screw_params
        rng_bg.random()
    rng_tex = np.random.default_rng(rng_bg.integers(1 << 32))
    texture = gaussian_filter(rng_tex.normal(0, 1, (H, W)), 1.5) * 0.02
    normal = _clean(base, texture, None)
    mask = np.zeros((H, W), dtype=bool)
    out = normal
    if defect is not None:
        spec, _ = _with_defect(base, defect, rng_def)
        out = _clean(spec, texture, np.random.default_rng(rng_def.integers(1 << 32)))
        mask = np.abs(out - normal).max(axis=2) > MASK_DIFF
    noise = rng_noise.normal(0, 0.01, out.shape)
    return np.round(np.clip(out + noise, 0, 1) * 255).astype(np.uint8), mask


def generate_dataset(
    seed: int = 0, n_train: int = 100, n_test_ok: int = 50, n_per_defect: int = 30,
) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    offset = seed * 100_000
    train = [(f"ok_{i:03d}.png", render_sample(offset + i)[0]) for i in range(n_train)]
    test = [(f"ok_{i:03d}.png", render_sample(offset + 50_000 + i)[0]) for i in range(n_test_ok)]
    masks = []
    k = 0
    for defect in DEFECTS:
        for j in range(n_per_defect):
            img, mask = render_sample(offset + 70_000 + k, defect)
            name = f"ng_{defect}_{j:03d}.png"
            test.append((name, img))
            masks.append((name, mask))
            k += 1
    return {"train": train, "test": test, "masks": masks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=DEFAULT_COUNTS["n_train"])
    parser.add_argument("--n-test-ok", type=int, default=DEFAULT_COUNTS["n_test_ok"])
    parser.add_argument("--n-per-defect", type=int, default=DEFAULT_COUNTS["n_per_defect"])
    args = parser.parse_args()
    data = generate_dataset(args.seed, args.n_train, args.n_test_ok, args.n_per_defect)
    out = write_dataset(Path(args.out), NAME, data)
    print(f"{out}: train {len(data['train'])}, test {len(data['test'])} ({len(data['masks'])} defective)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
