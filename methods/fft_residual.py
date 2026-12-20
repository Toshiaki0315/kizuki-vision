"""Kizuki-Vision detector: fft_residual."""
from __future__ import annotations

import numpy as np
from methods.base import soft_clip, VisualAnomalyDetectorBase, VisualMethodMetadata


class FftResidualDetector(VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="fft_residual",
        category="frequency",
        name_ja='FFT 周波数残差',
        name_en='FFT Spectral Residual',
        tag_ja="周期模様向き",
        tag_en="For periodic patterns",
        summary_ja='周波数領域で正常スペクトルとの差分を検出し、周期表面の欠陥を強調。',
        summary_en='Detects defects on periodic surfaces via FFT amplitude residual.',
        algorithm_ja='2次元FFTの振幅スペクトルと正常平均スペクトルの差分から異常マップを生成します。',
        algorithm_en='Uses 2D FFT log-amplitude deviation relative to normal images.',
        pros_ja=['金属・基板・布などの周期模様に強い', '全体傾向の変化を捉えやすい'],
        pros_en=['Strong on periodic textures', 'Captures global frequency shifts'],
        cons_ja=['位置特定がやや粗い', '非周期ワークには不向き'],
        cons_en=['Coarser localization', 'Less suited to irregular shapes'],
        default_params={'scale': 3.0},
    )

    def _fft_mag(self, img: np.ndarray) -> np.ndarray:
        return np.log(np.abs(np.fft.fft2(img.mean(axis=-1))) + 1e-6)

    def fit(self, normal_images: np.ndarray):
        self.spec_mean_ = np.mean([self._fft_mag(im) for im in normal_images], axis=0)
        self.tpl_ = np.mean(normal_images, axis=0)
        return self

    def score_map(self, image: np.ndarray) -> np.ndarray:
        diff_img = np.mean(np.abs(image - self.tpl_), axis=-1)
        spec_score = float(np.mean(np.abs(self._fft_mag(image) - self.spec_mean_)))
        return soft_clip(diff_img * float(self.params["scale"]) * (0.5 + spec_score))

