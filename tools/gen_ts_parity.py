"""Generate the fixture that pins the TypeScript port of the thresholding logic
(src/lib/analysis.ts) to methods/base.py.

    .venv/bin/python -m tools.gen_ts_parity   # rewrites src/lib/__fixtures__/parity.json

tests/test_ts_parity.py fails when the committed fixture is out of date.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from statistics import NormalDist

from methods.base import SMALL_CALIBRATION, compute_auto_threshold, defect_mask, extract_bboxes, normal_bound, region_score
from methods.refine import refine_regions
from methods.compare import auroc

FIXTURE = Path(__file__).resolve().parents[1] / "src" / "lib" / "__fixtures__" / "parity.json"
W, H = 24, 20


def _maps() -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(20261220)
    yy, xx = np.mgrid[0:H, 0:W]
    noise = np.round(rng.uniform(0, 0.3, (H, W)), 4)
    blob = noise.copy()
    blob += 0.7 * np.exp(-(((yy - 6) ** 2 + (xx - 7) ** 2) / 6.0))
    blob[14:18, 15:22] = 0.85  # second, rectangular region
    blob[2, 20] = 0.99  # isolated hot pixel
    diag = noise.copy()
    for i in range(12):  # diagonal line: one region only with 8-connectivity
        diag[4 + i, 3 + i] = 0.8
    flat = np.full((H, W), 0.25)
    return {k: np.round(np.clip(v, 0, 1), 4) for k, v in {"blob": blob, "diag": diag, "noise": noise, "flat": flat}.items()}


def _fixed(value: Optional[float]) -> Optional[float]:
    """Without the last digits, which differ between Python versions (the fixture is compared as text)."""
    return None if value is None else round(value, 12)


def build() -> Dict[str, Any]:
    maps = _maps()
    cases = []
    for name, amap in maps.items():
        for thr in (0.3, 0.5, 0.75):
            for min_area in (1, 5, 12):
                cases.append({
                    "map": name, "threshold": thr, "min_area": min_area,
                    "bboxes": extract_bboxes(amap >= thr, min_area=min_area, score_map=amap),
                })
    scores = [
        {"map": name, "min_area": a, "region_score": region_score(amap, a)}
        for name, amap in maps.items() for a in (1, 5, 12, 40)
    ]
    normals = [maps["noise"], maps["flat"]]
    autos = [{"min_area": a, "auto_threshold": compute_auto_threshold(normals, a)} for a in (1, 5, 12, 400)]
    all_maps = list(maps)  # every map as a "normal": four region scores to choose from
    fpr_autos = [
        {"min_area": a, "allowed_fpr": r,
         "auto_threshold": compute_auto_threshold([maps[k] for k in all_maps], a, allowed_fpr=r)}
        for a in (1, 12) for r in (0.0, 0.25, 0.5, 0.75)
    ]
    # More maps than SMALL_CALIBRATION: no fitted bound (the four maps, six times over).
    many = all_maps * 6
    assert len(many) > SMALL_CALIBRATION
    many_autos = [
        {"min_area": a, "allowed_fpr": r,
         "auto_threshold": compute_auto_threshold([maps[k] for k in many], a, allowed_fpr=r)}
        for a in (1, 12) for r in (0.0, 0.05, 0.25)
    ]
    # Every branch of AS241 (statistics.NormalDist.inv_cdf), which the TS port copies.
    quantiles = [{"p": p, "z": _fixed(NormalDist().inv_cdf(p))} for p in (1e-30, 1e-12, 0.001, 0.02, 0.3, 0.5, 0.9, 0.99, 1 - 1e-12)]
    bounds = [
        {"scores": s, "allowed_fpr": r, "bound": _fixed(normal_bound(s, r))}
        for s in ([0.173, 0.174, 0.181], [0.2, 0.25], [0.5], [0.3] * 21) for r in (0.0, 0.02, 0.1)
    ]
    # Regions narrowed to a focus (methods/refine.py): the focus is another map's high pixels.
    refine_cases = [
        {"map": m, "threshold": t, "min_area": a, "focus": f, "focus_threshold": ft,
         "mask": refine_regions(defect_mask(maps[m] >= t, a), maps[f] >= ft, a).ravel().astype(int).tolist(),
         "bboxes": extract_bboxes(maps[m] >= t, min_area=a, score_map=maps[m], focus=maps[f] >= ft)}
        for m, t, a, f, ft in [
            ("blob", 0.5, 5, "diag", 0.75), ("blob", 0.3, 1, "noise", 0.25), ("diag", 0.75, 12, "blob", 0.8),
            ("blob", 0.75, 5, "flat", 0.5),  # no focus pixel at all: every region whole
            ("blob", 0.5, 12, "blob", 0.95),  # too few focus pixels in either region: whole as well
        ]
    ]
    rng = np.random.default_rng(7)
    auroc_inputs = [
        ([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]),  # perfect
        ([1, 0, 1, 0], [0.5, 0.5, 0.2, 0.7]),  # ties
        ([0, 0, 0], [0.1, 0.2, 0.3]),  # one class only
        ([1, 0, 0, 1, 0, 1, 0], [0.31, 0.31, 0.2, 0.8, 0.9, 0.31, 0.05]),
        (rng.integers(0, 2, 40).tolist(), np.round(rng.uniform(0, 1, 40), 2).tolist()),
    ]
    aurocs = [{"labels": y, "scores": s, "auroc": auroc(y, s)} for y, s in auroc_inputs]
    return {
        "width": W, "height": H,
        "auroc_cases": aurocs,
        "maps": {k: v.ravel().tolist() for k, v in maps.items()},
        "bbox_cases": cases,
        "region_scores": scores,
        "auto_threshold": {"normals": ["noise", "flat"], "cases": autos},
        "auto_threshold_fpr": {"normals": all_maps, "cases": fpr_autos},
        "auto_threshold_many": {"normals": many, "cases": many_autos},
        "normal_quantiles": quantiles,
        "normal_bounds": bounds,
        "refine_cases": refine_cases,
    }


def render() -> str:
    return json.dumps(build(), indent=1) + "\n"


def main() -> int:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(render())
    print(f"wrote {FIXTURE}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
