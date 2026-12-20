"""Kizuki-Vision detector: padim_lite."""
from __future__ import annotations

import numpy as np
from methods.base import shrunk_pixel_std, soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class PadimLiteDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="padim_lite",
        category="distribution",
        name_ja='PaDiM-Lite (パッチ分布)',
        name_en='PaDiM-Lite (Patch Distribution)',
        tag_ja="少ない画像で安定",
        tag_en="Stable with few images",
        summary_ja='画像をパッチに分割し、各位置の特徴量分布（平均・分散）から異常度を算出。',
        summary_en='Lightweight PaDiM-style patch distribution anomaly localization.',
        algorithm_ja='各位置の RGB 値の平均・標準偏差を正常画像から学習し、チャネルごとに標準化した距離 (対角マハラノビス距離) を算出します。'
                     '正常画像が少なくても安定するよう、標準偏差は画像全体へ縮小推定し、8bit 量子化幅 (min_std) を下限にします。'
                     '本家 PaDiM は CNN 特徴のパッチ単位・全共分散を使います。',
        algorithm_en='Learns per-position RGB mean and std from normal images and scores the channel-standardized '
                     '(diagonal Mahalanobis) distance. The std is shrunk toward the image-wide value and floored at the '
                     '8-bit step (min_std) to stay stable with few images. Full PaDiM uses patch-level CNN features with full covariance.',
        pros_ja=['局所欠陥の位置特定精度が高い', 'GPUなしでもPoC検証しやすい'],
        pros_en=['Good defect localization', 'Easy to test on CPU for PoC'],
        cons_ja=['本格版はCNNバックボーンが必要', 'メモリ使用量が解像度で増える'],
        cons_en=['Full version needs CNN backbone', 'Memory scales with resolution'],
        default_params={'scale': 8.0, 'std_prior_weight': 4.0, 'min_std': 1.0 / 255.0},
    )

    def fit(self, normal_images: np.ndarray):
        self.mean_ = np.mean(normal_images, axis=0)
        self.std_ = shrunk_pixel_std(
            normal_images, float(self.params["std_prior_weight"]), float(self.params["min_std"])
        )
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        maha = np.sqrt(np.mean(((image - self.mean_) / self.std_) ** 2, axis=-1))
        return soft_clip(maha / float(self.params["scale"]))
