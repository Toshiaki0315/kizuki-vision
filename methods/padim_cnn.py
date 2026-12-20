"""PaDiM with pretrained CNN features (ResNet18, shared with PatchCore (CNN)).

Every position of the feature grid gets its own multivariate Gaussian, fit on
the normal images; a test patch scores its Mahalanobis distance to the
Gaussian of its position. Needs the same pretrained weights as PatchCore (CNN).
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from methods import patchcore_cnn as cnn
from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata
from methods.refine import RefinedLocalization

#: Folds used to measure distances of normal images the Gaussian did not see (score scale).
REF_FOLDS = 5
#: Images per batch when scoring (the Mahalanobis step holds (batch, positions, dims) tensors).
SCORE_BATCH = 32


def fit_gaussian(feats, eps: float):
    """Mean (P, d) and inverse covariance (P, d, d) per position of (n, h, w, d) features.

    The covariance is regularised with ``eps`` on the diagonal (as in the PaDiM
    paper), which also keeps it invertible with fewer images than dimensions.
    """
    import torch
    n, d = feats.shape[0], feats.shape[-1]
    x = feats.reshape(n, -1, d).to("cpu", torch.float64)
    mean = x.mean(0)
    xc = x - mean
    cov = torch.einsum("npi,npj->pij", xc, xc) / max(n - 1, 1)
    cov = cov + float(eps) * torch.eye(d, dtype=cov.dtype)
    return mean, torch.linalg.inv(cov)


def mahalanobis(x, mean, inv):
    """Mahalanobis distance of (n, P, d) features to the per-position Gaussians -> (n, P)."""
    import torch
    diff = x.to(mean.dtype) - mean
    m = torch.einsum("npi,pij,npj->np", diff, inv, diff)
    return m.clamp_min(0).sqrt()


class PadimCnnDetector(RefinedLocalization, VisualAnomalyDetectorBase):
    METADATA = VisualMethodMetadata(
        id="padim_cnn",
        category="deep",
        name_ja="PaDiM (CNN 特徴)",
        name_en="PaDiM (CNN features)",
        tag_ja="高精度・CNN 特徴",
        tag_en="High accuracy, CNN features",
        summary_ja="学習済み CNN (ResNet18) の中間特徴について、画像の位置ごとに正常品の多変量正規分布を作り、マハラノビス距離で欠陥を検出。",
        summary_en="Fits a multivariate Gaussian of pretrained CNN (ResNet18) features at every image position and scores the Mahalanobis distance.",
        algorithm_ja=(
            "PatchCore (CNN 特徴) と同じ ResNet18 の layer2・layer3 特徴 (384 次元、1/8 解像度) から、"
            "乱数で選んだ 100 次元を使います。特徴マップの位置ごとに、正常画像の特徴の平均と共分散行列を求め "
            "(対角に 0.01 を足して安定化)、各テストパッチの「同じ位置の正規分布」からのマハラノビス距離を異常度とします。"
            "PatchCore が「全画像・全位置の正常パッチから一番近いもの」と比べるのに対し、PaDiM は「その位置にふつう何があるか」と比べます。"
            "CNN の広い視野で欠陥の周りまで距離が上がる分は、PatchCore (CNN) と同じく近傍 (3×3) の最大値との比を掛けて弱めます。"
            "距離マップを拡大・ガウスぼかしし、学習に使っていない正常画像の距離の分布で正規化します。"
            "学習時に、学習画像の 2 割に疑似欠陥 (画像の別の場所の小片を色をずらして貼ったもの。部品のある画像では部品の上) を作り、残りで学習したモデルで、画素単位の手法 (PCA パッチ再構成・PaDiM-Lite・画素 Z スコア) で検出領域を絞ったときの IoU を比べます。いちばん良い手法 (どれも絞らないより良くなければ絞らない) を選び、判定はそのまま、検出した各領域をその手法も異常とした画素だけに絞って表示します (その画素がない領域はそのまま)。"
        ),
        algorithm_en=(
            "Uses 100 randomly chosen dimensions of the same ResNet18 layer2 + layer3 features as PatchCore (CNN) "
            "(384 dimensions, 1/8 resolution). For every position of the feature map it fits the mean and covariance "
            "of the normal images' features (0.01 added to the diagonal), and a test patch scores its Mahalanobis "
            "distance to the Gaussian of its own position. Where PatchCore compares with the nearest normal patch from "
            "any image and any position, PaDiM asks what normally appears at that position. As in PatchCore (CNN), "
            "each distance is multiplied by its ratio to the highest of its 3x3 neighbours to cut the slopes the CNN's "
            "wide receptive field spreads around a defect. The distance map is upsampled, Gaussian-smoothed and normalized by the distances of normal images left out of the fit. "
            "When fitting, synthetic defects (a small piece of the image pasted elsewhere with its colour shifted, on the part when there is one) are put into a fifth of the training images, and models fitted on the rest compare the IoU of the detected regions narrowed by a pixel-level method (PCA patch reconstruction, PaDiM-Lite, pixel z-score). The best one is chosen (none unless it beats the regions as they are); the verdict stays, and each detected region is shown narrowed to the pixels that method also flags (kept whole when it flags none)."
        ),
        pros_ja=[
            "推論が速く、正常画像が増えてもメモリと時間がほぼ一定 (位置ごとの平均と共分散だけを持つ)",
            "位置ごとの「ふつう」を覚えるので、決まった位置にあるべき部品の欠けや色違いに強い",
        ],
        pros_en=[
            "Fast inference; memory and time barely grow with more normal images (only a mean and covariance per position)",
            "Learns what is normal at each position, so missing or wrong parts at fixed places stand out",
        ],
        cons_ja=[
            "位置がそろっていることが前提。向きや位置がばらつく対象 (ネジなど) は前処理の位置合わせが必要",
            "正常画像が少ない (特徴の次元 100 より少ない) と共分散が正しく求まらず、正規化と閾値が不安定",
            "PyTorch と学習済み重み (約45MB) が必要",
        ],
        cons_en=[
            "Assumes aligned images; objects with varying pose (e.g. screws) need the alignment preprocessing",
            "With few normal images (fewer than the 100 feature dimensions) the covariance is poorly estimated",
            "Needs PyTorch and pretrained weights (~45 MB)",
        ],
        default_params={
            "input_size": 256,
            "dims": 100,
            "eps": 0.01,
            "sharpen_radius": 1,
            "sharpen_power": 1.0,
            "headroom": 2.0,
            "seed": 0,
            "refine": True,
        },
    )

    # --- features -----------------------------------------------------------

    def _channels(self) -> np.ndarray:
        """The random feature dimensions used (fixed by ``seed``)."""
        rng = np.random.default_rng(int(self.params["seed"]))
        dims = min(int(self.params["dims"]), cnn.FEATURE_DIM)
        return np.sort(rng.choice(cnn.FEATURE_DIM, size=dims, replace=False))

    def _features(self, images: np.ndarray):
        """(N, H, W, 3) images -> (N, h/8, w/8, dims) features on the CPU (float64)."""
        import torch
        feats = cnn.cnn_features(images, int(self.params["input_size"]))
        idx = torch.as_tensor(self._channels(), device=feats.device)
        # MPS has no float64: move to the CPU first, then convert.
        return feats.index_select(-1, idx).cpu().to(torch.float64)

    # --- Gaussians ------------------------------------------------------------

    def _fit_features(self, feats, scale: ScoreScale | None = None) -> "PadimCnnDetector":
        """Gaussians from (n, h, w, d) training features; the score scale too unless given."""
        import torch
        n = feats.shape[0]
        eps = float(self.params["eps"])
        self.channels_ = self._channels()
        self.mean_, self.inv_cov_ = fit_gaussian(feats, eps)
        if scale is not None:
            self.scale_ = scale
            return self
        flat = feats.reshape(n, -1, feats.shape[-1])
        if n >= 2:
            # Distances of normal images the Gaussian did not see: in-sample ones are too small.
            ref = []
            for held in np.array_split(np.arange(n), min(REF_FOLDS, n)):
                keep = torch.as_tensor(np.setdiff1d(np.arange(n), held))
                mean, inv = fit_gaussian(feats[keep], eps)
                ref.append(mahalanobis(flat[torch.as_tensor(held)], mean, inv).numpy().ravel())
            ref = np.concatenate(ref)
        else:
            ref = mahalanobis(flat, self.mean_, self.inv_cov_).numpy().ravel()
        self.scale_ = ScoreScale.fit([ref], float(self.params["headroom"]))
        return self

    def _maps_from_features(self, grids, shape: Tuple[int, int]) -> List[np.ndarray]:
        import torch.nn.functional as F
        n, gh, gw, d = grids.shape
        maps: List[np.ndarray] = []
        sigma = max(4.0 * max(shape) / float(self.params["input_size"]), 0.5)
        for start in range(0, n, SCORE_BATCH):
            part = grids[start:start + SCORE_BATCH]
            dist = mahalanobis(part.reshape(len(part), -1, d), self.mean_, self.inv_cov_).reshape(len(part), 1, gh, gw)
            dist = cnn.sharpen(dist, int(self.params["sharpen_radius"]), float(self.params["sharpen_power"]))
            up = F.interpolate(dist.float(), size=shape, mode="bilinear", align_corners=False)
            maps.extend(self.scale_.apply(gaussian_filter(raw, sigma=sigma)) for raw in up[:, 0].numpy())
        return maps

    # --- VisualAnomalyDetectorBase -------------------------------------------

    def fit(self, normal_images: np.ndarray):
        cached = getattr(self, "_cached_fit", None)
        self._cached_fit = None
        if cached is not None and cached[0] is normal_images:
            self.channels_, self.mean_, self.inv_cov_, self.scale_ = cached[1]
            return self
        return self._fit_features(self._features(normal_images))

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return self._maps_from_features(self._features(image[None]), image.shape[:2])[0]

    def anomaly_maps(self, images: np.ndarray) -> List[np.ndarray]:
        images = np.asarray(images)
        if len(images) == 0:
            return []
        maps = self._maps_from_features(self._features(images), images.shape[1:3])
        return [np.clip(np.nan_to_num(m, nan=0.0), 0.0, 1.0) for m in maps]

    def _held_out_maps(self, normal_images: np.ndarray, folds: List[np.ndarray]) -> List[np.ndarray]:
        """Held-out maps with the CNN run once; each fold refits only the Gaussians.

        Every fold uses the score scale of the final model (fit on all images),
        so the auto threshold is set on the same scale it is later applied to,
        and the costly reference folds run only once.
        """
        import torch
        feats = self._features(normal_images)
        n = len(normal_images)
        final = type(self)(self.params)._fit_features(feats)
        maps: List[np.ndarray] = []
        for held in folds:
            keep = torch.as_tensor(np.setdiff1d(np.arange(n), held))
            fold = type(self)(self.params)._fit_features(feats[keep], scale=final.scale_)
            maps.extend(fold._maps_from_features(feats[torch.as_tensor(np.asarray(held))], normal_images.shape[1:3]))
        # The final fit() reuses this model instead of running the CNN again.
        self._cached_fit = (normal_images, (final.channels_, final.mean_, final.inv_cov_, final.scale_))
        return maps

    def __getstate__(self) -> Any:  # pragma: no cover - not pickled in normal use
        state = dict(self.__dict__)
        state.pop("_cached_fit", None)
        return state
