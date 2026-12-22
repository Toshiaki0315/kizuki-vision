"""Kizuki-Vision detector: patchcore_lite."""
from __future__ import annotations

import numpy as np
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata, peak_position


def nearest_other_distances(per_image, k: int = 8) -> np.ndarray:
    """Distance from every patch to the nearest patch of a *different* image.

    Same result as building one tree per held-out image, but with a single tree:
    query the k nearest neighbours, keep the first one owned by another image,
    and widen k only for the (rare) patches whose neighbours all share its image.
    """
    from scipy.spatial import cKDTree
    if len(per_image) < 2:
        raise ValueError("nearest_other_distances needs patches from at least two images")
    bank = np.vstack(per_image)
    owner = np.repeat(np.arange(len(per_image)), [len(v) for v in per_image])
    tree = cKDTree(bank)
    out = np.empty(len(bank))
    todo = np.arange(len(bank))
    k = max(1, int(k))
    while len(todo):
        kk = min(k + 1, len(bank))
        dist, idx = tree.query(bank[todo], k=kk)
        dist, idx = dist.reshape(len(todo), -1), idx.reshape(len(todo), -1)
        other = owner[idx] != owner[todo][:, None]
        hit = other.any(axis=1)
        out[todo[hit]] = dist[hit, other[hit].argmax(axis=1)]
        todo = todo[~hit]
        k *= 4
    return out


class PatchcoreLiteDetector(VisualAnomalyDetectorBase):
    COMPARES = "nearest"
    METADATA = VisualMethodMetadata(
        id="patchcore_lite",
        category="memory",
        name_ja='PatchCore-Lite (メモリバンク)',
        name_en='PatchCore-Lite (Memory Bank)',
        tag_ja="位置ズレに強い",
        tag_en="Tolerates misalignment",
        summary_ja='正常パッチ特徴をメモリバンクに保存し、最近傍距離で欠陥を検出。',
        summary_en='Memory-bank patch nearest-neighbor anomaly detector (lightweight variant).',
        algorithm_ja='4x4 パッチ平均色ベクトルを保持し、各テストパッチから最近傍の正常パッチまでの距離を求めます。スコアは正常画像の生スコア分布 (中央値→0、99%点→1/headroom) で正規化します。',
        algorithm_en='Stores normal patch vectors and scores each test patch by nearest-neighbor distance. Scores are normalized by the normal raw-score distribution (median -> 0, 99th percentile -> 1/headroom).',
        pros_ja=['位置ズレが多少あっても高精度', '教師なし外観検査の代表手法'],
        pros_en=['Handles slight misalignment well', 'Flagship paradigm for visual AD'],
        cons_ja=['正常枚数が増えると推論が遅くなる', '本格版はResNet/WideResNet推奨', '正常画像が少ない (10枚程度以下) と基準距離・閾値が不安定'],
        cons_en=['Slower with huge memory banks', 'Full version uses pretrained CNN', 'Reference distance and threshold are unstable with few (~10 or fewer) normal images'],
        default_params={'patch': 4, 'headroom': 2.0},
    )

    def _patches(self, img: np.ndarray, p: int):
        h, w, c = img.shape
        gh, gw = max(1, h // p), max(1, w // p)
        crop = img[:gh * p, :gw * p].reshape(gh, p, gw, p, c)
        return crop.mean(axis=(1, 3)).reshape(-1, c), (gh, gw), (h, w)

    def fit(self, normal_images: np.ndarray):
        from scipy.spatial import cKDTree
        p = int(self.params["patch"])
        per_image = [self._patches(im, p)[0] for im in normal_images]
        self.bank_ = np.vstack(per_image)
        self.tree_ = cKDTree(self.bank_)
        if len(per_image) > 1:
            # Reference = distance to the nearest patch of a *different* normal image
            # (in-sample distance to itself would always be 0).
            ref = nearest_other_distances(per_image)
        elif len(self.bank_) > 1:
            ref = self.tree_.query(self.bank_, k=2)[0][:, 1]
        else:
            ref = np.zeros(1)
        self.scale_ = ScoreScale.fit([ref], float(self.params["headroom"]))
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        p = int(self.params["patch"])
        vecs, (gh, gw), (h, w) = self._patches(image, p)
        grid = self.tree_.query(vecs)[0].reshape(gh, gw)
        up = np.repeat(np.repeat(grid, p, axis=0), p, axis=1)
        out = np.full((h, w), self.scale_.offset, dtype=float)
        out[:up.shape[0], :up.shape[1]] = up
        return self.scale_.apply(out)

    def nearest_normal(self, images, maps):
        p = int(self.params["patch"])
        out = []
        for image, amap in zip(images, maps):
            peak = peak_position(amap)
            if peak is None:
                out.append(None)
                continue
            vecs, (gh, gw), _ = self._patches(image, p)
            gy, gx = min(peak[0] // p, gh - 1), min(peak[1] // p, gw - 1)
            row = int(self.tree_.query(vecs[gy * gw + gx])[1])
            index, cell = divmod(row, gh * gw)  # the bank holds every patch, image by image
            by, bx = divmod(cell, gw)
            out.append({"index": index, "box": [bx * p, by * p, p, p], "at": [gx * p, gy * p, p, p]})
        return out
