"""Kizuki-Vision detector: local_variance."""
from __future__ import annotations

import numpy as np
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata


class LocalVarianceDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="local_variance",
        category="texture",
        name_ja='局所分散テクスチャ法',
        name_en='Local Variance Texture',
        tag_ja="表面の荒れに強い",
        tag_en="Good at surface roughness",
        summary_ja='平滑面とザラつき・クラックの分散差を捉えるテクスチャ異常検知。',
        summary_en='Flags abnormal local roughness or smoothness via neighborhood variance.',
        algorithm_ja='uniform_filter で局所分散を算出し、正常画像の平均分散マップと比較します。スコアは正常画像の生スコア分布 (中央値→0、99%点→1/headroom) で正規化します。',
        algorithm_en='Computes local variance difference from normal reference using uniform filtering. Scores are normalized by the normal raw-score distribution (median -> 0, 99th percentile -> 1/headroom).',
        pros_ja=['表面荒れ・打痕・異物に強い', '高速で省メモリ'],
        pros_en=['Detects roughness and dents', 'Fast and low memory'],
        cons_ja=['緩やかな色変化のみには弱い', 'ウィンドウ幅調整が必要'],
        cons_en=['Weak on smooth discoloration', 'Requires window tuning'],
        default_params={'size': 5, 'headroom': 2.0},
    )

    def _lvar(self, img: np.ndarray, k: int) -> np.ndarray:
        from scipy.ndimage import uniform_filter
        g = img.mean(axis=-1)
        m = uniform_filter(g, size=k)
        m2 = uniform_filter(g * g, size=k)
        return np.maximum(0.0, m2 - m * m)

    def _raw(self, image: np.ndarray) -> np.ndarray:
        return np.abs(self._lvar(image, int(self.params["size"])) - self.v_mean_)

    def fit(self, normal_images: np.ndarray):
        k = int(self.params["size"])
        self.v_mean_ = np.mean([self._lvar(im, k) for im in normal_images], axis=0)
        self.scale_ = ScoreScale.fit([self._raw(im) for im in normal_images], float(self.params["headroom"]))
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return self.scale_.apply(self._raw(image))
