"""Kizuki-Vision detector: gmm_color."""
from __future__ import annotations

import numpy as np
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata


class GmmColorDetector(VisualAnomalyDetectorBase):
    COMPARES = "color"
    METADATA = VisualMethodMetadata(
        id="gmm_color",
        category="distribution",
        name_ja='GMM 色分布モデル',
        name_en='GMM Color Model',
        tag_ja="多色ワーク向き",
        tag_en="For multi-colour parts",
        summary_ja='混合ガウス分布で正常色の多峰性分布をモデル化する確率的手法。',
        summary_en='Models multi-modal normal color distribution using Gaussian Mixture Model.',
        algorithm_ja='正常画像のRGB値に対してGMMを学習し、負の対数尤度から異常スコアマップを作成します。スコアは正常画像の生スコア分布 (中央値→0、99%点→1/headroom) で正規化します。',
        algorithm_en='Scores pixels by negative log-likelihood under a fitted GMM. Scores are normalized by the normal raw-score distribution (median -> 0, 99th percentile -> 1/headroom).',
        pros_ja=['基板・はんだ・銅線など複数色が混在するワークに強い', '確率的に解釈可能'],
        pros_en=['Great for multi-color targets like PCBs', 'Probabilistic scoring'],
        cons_ja=['空間位置は考慮しない', '成分数 k の調整が必要'],
        cons_en=['No spatial awareness', 'Needs component count k'],
        default_params={'n_components': 3, 'random_state': 42, 'headroom': 2.0},
    )

    def _nll(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        return -self.model_.score_samples(image.reshape(-1, 3)).reshape(h, w)

    def fit(self, normal_images: np.ndarray):
        from sklearn.mixture import GaussianMixture
        flat = normal_images.reshape(-1, 3)
        step = max(1, len(flat) // 3000)
        self.model_ = GaussianMixture(
            n_components=int(self.params["n_components"]),
            random_state=int(self.params["random_state"]),
        ).fit(flat[::step])
        self.scale_ = ScoreScale.fit([self._nll(im) for im in normal_images], float(self.params["headroom"]))
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return self.scale_.apply(self._nll(image))
