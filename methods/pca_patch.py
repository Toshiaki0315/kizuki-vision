"""Kizuki-Vision detector: pca_patch."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class PcaPatchDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="pca_patch",
        category="linear",
        name_ja='PCA パッチ再構成',
        name_en='PCA Patch Reconstruction',
        tag_ja="高速・軽量",
        tag_en="Fast and light",
        summary_ja='正常画像のパッチを主成分分析で圧縮・復元し、復元誤差で異常を検知。',
        summary_en='Fits PCA on normal image patches and maps reconstruction error.',
        algorithm_ja='局所パッチの低次元表現を学習し、再現できない箇所を異常としてハイライトします。',
        algorithm_en='Learns linear subspace of normal patches; error highlights anomalies.',
        pros_ja=['学習・推論が高速', '多変量特徴の圧縮に有効'],
        pros_en=['Fast training and inference', 'Compact representation'],
        cons_ja=['非線形な複雑欠陥には限界がある', 'パッチサイズ調整が必要'],
        cons_en=['Linear only', 'Requires tuning patch size'],
        default_params={'n_components': 3, 'scale': 0.4},
    )

    def fit(self, normal_images: np.ndarray):
        from sklearn.decomposition import PCA
        self.shape_ = normal_images.shape[1:]
        flat = normal_images.reshape(len(normal_images), -1)
        k = min(int(self.params["n_components"]), max(1, len(flat) - 1), flat.shape[1])
        self.pca_ = PCA(n_components=k).fit(flat)
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        flat = image.reshape(1, -1)
        recon = self.pca_.inverse_transform(self.pca_.transform(flat)).reshape(self.shape_)
        err = np.mean(np.abs(image - recon), axis=-1)
        return soft_clip(err / float(self.params["scale"]))

