"""Kizuki-Vision detector: color_hist_diff."""
from __future__ import annotations

import numpy as np
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata


class ColorHistDiffDetector(VisualAnomalyDetectorBase):
    COMPARES = "color"
    METADATA = VisualMethodMetadata(
        id="color_hist_diff",
        category="cv",
        name_ja='色距離マップ (RGB)',
        name_en='Color Distance Map',
        tag_ja="色の変化に強い",
        tag_en="Good at colour changes",
        summary_ja='正常画像の平均色分布から大きく外れた色異常を検出。',
        summary_en='Flags pixels whose RGB color deviates from normal global color distribution.',
        algorithm_ja='正常画像全体のRGB平均と共分散を用いて各画素の色距離を計算します。スコアは正常画像の生スコア分布 (中央値→0、99%点→1/headroom) で正規化します。',
        algorithm_en='Computes standardized RGB distance from normal global color mean. Scores are normalized by the normal raw-score distribution (median -> 0, 99th percentile -> 1/headroom).',
        pros_ja=['変色・焼け・異物混入に強い', '位置ズレに比較的頑健'],
        pros_en=['Strong on discoloration and foreign objects', 'Robust to shifts'],
        cons_ja=['正常色と同じ形の欠陥に弱い', '照明変動の影響を受けやすい'],
        cons_en=['Misses same-color structural defects', 'Sensitive to lighting'],
        default_params={'headroom': 2.0},
    )

    def _raw(self, image: np.ndarray) -> np.ndarray:
        return np.linalg.norm((image - self.mean_) / self.std_, axis=-1)

    def fit(self, normal_images: np.ndarray):
        flat = normal_images.reshape(-1, 3)
        self.mean_ = np.mean(flat, axis=0)
        self.std_ = np.std(flat, axis=0) + 1e-4
        self.scale_ = ScoreScale.fit([self._raw(im) for im in normal_images], float(self.params["headroom"]))
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return self.scale_.apply(self._raw(image))
