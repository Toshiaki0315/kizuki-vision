"""Kizuki-Vision detector: mahalanobis_global."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class MahalanobisGlobalDetector(VisualAnomalyDetectorBase):
    COMPARES = "color"
    METADATA = VisualMethodMetadata(
        id="mahalanobis_global",
        category="statistical",
        name_ja='マハラノビス色距離',
        name_en='Global Mahalanobis Color',
        tag_ja="高速・シンプル",
        tag_en="Fast and simple",
        summary_ja='RGBチャネル間の相関を考慮して色異常を検出する古典的手法。',
        summary_en='Multivariate Mahalanobis distance across RGB color channels.',
        algorithm_ja='正常画像のRGB平均と共分散行列の逆行列を用い、全画素の距離を計算します。',
        algorithm_en='Scores each pixel using inverse RGB covariance matrix.',
        pros_ja=['非常に高速でシンプル', 'RGB相関の崩れ（変色）に強い'],
        pros_en=['Ultra-fast and simple', 'Catches subtle color correlation shifts'],
        cons_ja=['正規分布前提', '位置依存の欠陥構造は捉えにくい'],
        cons_en=['Assumes Gaussian color', 'Ignores spatial structure'],
        default_params={'scale': 6.0},
    )

    def fit(self, normal_images: np.ndarray):
        flat = normal_images.reshape(-1, 3)
        self.mean_ = np.mean(flat, axis=0)
        cov = np.cov(flat, rowvar=False) + np.eye(3) * 1e-4
        self.inv_cov_ = np.linalg.inv(cov)
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        diff = image - self.mean_
        d = np.sqrt(np.maximum(0.0, np.einsum("ijc,cd,ijd->ij", diff, self.inv_cov_, diff)))
        return soft_clip(d / float(self.params["scale"]))

