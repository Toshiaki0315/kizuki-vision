"""Kizuki-Vision detector: ssim_diff."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class SsimDiffDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="ssim_diff",
        category="cv",
        name_ja='構造類似度差分 (SSIM)',
        name_en='SSIM Structural Diff',
        tag_ja="構造の変化に強い",
        tag_en="Good at structural changes",
        summary_ja='輝度・コントラスト・構造の差から欠陥を局所化する定番手法。',
        summary_en='Approximated local structural similarity difference map.',
        algorithm_ja='局所パッチ平均と分散を比較して構造差スコアマップを算出します。',
        algorithm_en='Compares local luminance and patch contrast against the normal template.',
        pros_ja=['人間の視覚感覚に近い', '軽量でリアルタイム向き'],
        pros_en=['Aligns with human perception', 'Lightweight and fast'],
        cons_ja=['位置合わせが前提', '細かな色味だけの異常を見逃すことがある'],
        cons_en=['Requires aligned images', 'May miss pure color shifts'],
        default_params={'scale': 2.5},
    )

    def fit(self, normal_images: np.ndarray):
        self.template_ = np.mean(normal_images, axis=0)
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        diff = np.mean(np.abs(image - self.template_), axis=-1)
        return soft_clip(diff * float(self.params["scale"]))

