"""Kizuki-Vision detector: edge_diff."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class EdgeDiffDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="edge_diff",
        category="cv",
        name_ja='エッジ差分法',
        name_en='Edge Gradient Diff',
        tag_ja="キズ・ひびに敏感",
        tag_en="Sensitive to scratches, cracks",
        summary_ja='輝度勾配（エッジ強度）の差分からキズ・クラック・バリを検出。',
        summary_en='Detects scratches, cracks, and burrs via gradient magnitude differences.',
        algorithm_ja='水平・垂直勾配の大きさを正常平均エッジマップと比較します。',
        algorithm_en='Compares gradient magnitude maps against normal reference edge magnitude.',
        pros_ja=['キズやひび割れに敏感', '照明変化に比較的強い'],
        pros_en=['Sensitive to cracks and scratches', 'Relatively robust to brightness shifts'],
        cons_ja=['ぼやけた変色には弱い', 'ノイズが多い画像では誤検知しやすい'],
        cons_en=['Weak on smooth color defects', 'Sensitive to high-frequency noise'],
        default_params={'scale': 4.0},
    )

    def _grad(self, img: np.ndarray) -> np.ndarray:
        gray = img.mean(axis=-1)
        gy, gx = np.gradient(gray)
        return np.sqrt(gx**2 + gy**2)

    def fit(self, normal_images: np.ndarray):
        self.edge_mean_ = np.mean([self._grad(im) for im in normal_images], axis=0)
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return soft_clip(np.abs(self._grad(image) - self.edge_mean_) * float(self.params["scale"]))

