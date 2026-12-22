"""Kizuki-Vision detector: isolation_forest_patch."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class IsolationForestPatchDetector(VisualAnomalyDetectorBase):
    COMPARES = "color"
    METADATA = VisualMethodMetadata(
        id="isolation_forest_patch",
        category="ensemble",
        name_ja='Isolation Forest (画素)',
        name_en='Isolation Forest (Pixel)',
        tag_ja="分布の仮定が不要",
        tag_en="No distribution assumed",
        summary_ja='RGB特徴をIsolation Forestで孤立度評価し異常領域をスコア化。',
        summary_en='Scores pixel RGB vectors by Isolation Forest isolation depth.',
        algorithm_ja='正常画像からサンプリングした画素特徴で木構造アンサンブルを学習します。',
        algorithm_en='Trains an Isolation Forest on sampled normal pixel features.',
        pros_ja=['分布仮定が不要', '異物や極端な色欠陥に強い'],
        pros_en=['Distribution-free', 'Strong on foreign colors'],
        cons_ja=['空間的な位置情報は見ない', '推論がやや重め'],
        cons_en=['Ignores spatial context', 'Moderate inference cost'],
        default_params={'n_estimators': 50, 'random_state': 42},
    )

    def fit(self, normal_images: np.ndarray):
        from sklearn.ensemble import IsolationForest
        flat = normal_images.reshape(-1, 3)
        step = max(1, len(flat) // 2000)
        self.model_ = IsolationForest(
            n_estimators=int(self.params["n_estimators"]),
            random_state=int(self.params["random_state"]),
        ).fit(flat[::step])
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        raw = -self.model_.score_samples(image.reshape(-1, 3)).reshape(h, w)
        return soft_clip((raw - 0.35) / 0.45)

