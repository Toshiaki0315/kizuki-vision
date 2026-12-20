"""Kizuki-Vision detector: pixel_zscore."""
from __future__ import annotations

import numpy as np
from methods.base import shrunk_pixel_std, soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class PixelZscoreDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="pixel_zscore",
        category="statistical",
        name_ja='画素 Zスコア法',
        name_en='Pixel-wise Z-Score',
        tag_ja="基本・解釈容易",
        tag_en="Basic, easy to read",
        summary_ja='各画素の平均・標準偏差からの乖離で異常領域を可視化する基本手法。',
        summary_en='Baseline pixel-wise Z-score distance from normal reference mean.',
        algorithm_ja='正常画像の各画素ごとの平均・標準偏差を学習し、テスト画像の乖離を正規化します。'
                     '正常画像が少ないと画素ごとの標準偏差が不安定なため、画像全体の標準偏差へ縮小推定'
                     '(std_prior_weight 枚分の仮想データ) し、8bit 量子化幅 (min_std) を下限にします。',
        algorithm_en='Learns per-pixel mean and std and maps normalized L2 deviation to [0, 1]. '
                     'Per-pixel variance is shrunk toward the image-wide (pooled) variance, weighted as '
                     'std_prior_weight virtual images, and floored at the 8-bit step (min_std) so few normal images stay stable.',
        pros_ja=['非常に高速で解釈が容易', '位置決めされたワークに強い'],
        pros_en=['Very fast and interpretable', 'Strong for well-aligned parts'],
        cons_ja=['位置ズレ・照明変化に弱い', '非定常テクスチャには不向き', '正常画像が数枚だと分散推定が粗い'],
        cons_en=['Sensitive to alignment and lighting', 'Weak on random textures', 'Coarse variance estimate with only a few normal images'],
        default_params={'scale': 6.0, 'std_prior_weight': 4.0, 'min_std': 1.0 / 255.0},
    )

    def fit(self, normal_images: np.ndarray):
        self.mean_ = np.mean(normal_images, axis=0)
        self.std_ = shrunk_pixel_std(
            normal_images, float(self.params["std_prior_weight"]), float(self.params["min_std"])
        )
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        z = np.mean(np.abs(image - self.mean_) / self.std_, axis=-1)
        return soft_clip(z / float(self.params["scale"]))

