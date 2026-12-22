"""PatchCore with pretrained CNN features (ResNet18, PyTorch, Apple Silicon GPU via MPS).

The pretrained ImageNet weights are not part of the repository: scripts/setup_python.sh
downloads them into the PyTorch cache (``tools.fetch_weights``).

Environment variables (mainly for tests):
    KIZUKI_TORCH_DEVICE  cpu | mps | auto (default: mps when available)
    KIZUKI_CNN_WEIGHTS   pretrained (default) | random (no download; tests only)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from methods.base import ScoreScale, VisualAnomalyDetectorBase, VisualMethodMetadata, peak_position
from methods.refine import RefinedLocalization

WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_FILE = "resnet18-f37072fd.pth"
FEATURE_DIM = 128 + 256  # ResNet18 layer2 + layer3 channels
BATCH = 16
BANK_CHUNK = 32768
QUERY_CHUNK = 8192  # query rows per distance block (several images at once)
PROJECTION_DIM = 128  # coreset selection works on a random projection, as in PatchCore
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def weights_path() -> Path:
    """Where torchvision keeps the ResNet18 weights (``<torch hub dir>/checkpoints``)."""
    import torch
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_FILE


def device():
    import torch
    choice = os.environ.get("KIZUKI_TORCH_DEVICE", "auto").lower()
    if choice == "cpu" or (choice == "auto" and not torch.backends.mps.is_available()):
        return torch.device("cpu")
    return torch.device("mps")


@lru_cache(maxsize=2)
def _extractor(pretrained: bool, device_name: str):
    """ResNet18 truncated after layer3, in eval mode on ``device_name``."""
    import torch
    from torchvision.models import resnet18

    if pretrained:
        path = weights_path()
        if not path.exists():
            raise RuntimeError(
                f"CNN の学習済み重みがありません ({path})。scripts/setup_python.sh を実行してください。 / "
                f"Pretrained CNN weights not found ({path}); run scripts/setup_python.sh."
            )
        model = resnet18()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        torch.manual_seed(0)
        model = resnet18()
    model.eval().to(device_name)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def greedy_coreset(points, n: int, first: int = 0):
    """Indices of ``n`` rows chosen by greedy k-center selection (PatchCore's coreset).

    Each step adds the row farthest from everything chosen so far, so rare but
    normal patches stay in the memory bank (a random subsample would drop them).
    Runs on the points' device without host synchronisation per step.
    """
    import torch
    n = min(int(n), len(points))
    norms = (points * points).sum(1)
    chosen = torch.empty(n, dtype=torch.long, device=points.device)
    cur = torch.tensor([int(first)], dtype=torch.long, device=points.device)
    nearest = torch.full((len(points),), float("inf"), device=points.device)
    for k in range(n):
        chosen[k:k + 1] = cur
        p = torch.index_select(points, 0, cur)[0]
        d = torch.addmv(norms + norms.index_select(0, cur), points, p, alpha=-2.0)
        torch.minimum(nearest, d, out=nearest)
        cur = torch.argmax(nearest).view(1)
    return chosen


def sharpen(dist, radius: int, power: float):
    """Scale each grid distance by ``(d / local peak) ** power``.

    A CNN feature sees a wide neighbourhood, so a small defect raises the
    distance of every grid cell whose receptive field contains it: a wide hill
    around the defect. Cells below the highest distance within ``radius`` cells
    (the hill's slopes) are pushed down, the peak itself and flat (normal)
    areas stay. ``dist`` is (N, 1, h, w); ``radius=0`` turns it off.
    """
    if radius <= 0:
        return dist
    import torch.nn.functional as F
    peak = F.max_pool2d(dist, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return dist * (dist / peak.clamp_min(1e-12)) ** float(power)


def _uses_pretrained() -> bool:
    return os.environ.get("KIZUKI_CNN_WEIGHTS", "pretrained").lower() != "random"


def input_shape(h: int, w: int, size: int) -> Tuple[int, int]:
    """CNN input with ``size`` on the long side, both sides multiples of 16."""
    scale = size / max(h, w)
    return (max(32, int(round(h * scale / 16)) * 16), max(32, int(round(w * scale / 16)) * 16))


def cnn_features(images: np.ndarray, size: int):
    """(N, H, W, 3) images in [0, 1] -> (N, h/8, w/8, 384) patch features on the device.

    ResNet18 layer2 and the upsampled layer3, averaged over 3x3 neighbours.
    Shared by the CNN methods (PatchCore, PaDiM).
    """
    import torch
    import torch.nn.functional as F

    dev = device()
    model = _extractor(_uses_pretrained(), str(dev))
    images = np.asarray(images, dtype=np.float32)
    h_in, w_in = input_shape(images.shape[1], images.shape[2], size)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for start in range(0, len(images), BATCH):
            x = torch.from_numpy(images[start:start + BATCH]).permute(0, 3, 1, 2).to(dev)
            x = F.interpolate(x, size=(h_in, w_in), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            f2 = model.layer2(model.layer1(x))
            f3 = model.layer3(f2)
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            f = F.avg_pool2d(torch.cat([f2, f3], dim=1), kernel_size=3, stride=1, padding=1)
            out.append(f.permute(0, 2, 3, 1).contiguous())
    return torch.cat(out, dim=0)


def cell_box(gy: int, gx: int, grid: Tuple[int, int], shape: Tuple[int, int]) -> List[int]:
    """``[x, y, w, h]`` in image pixels of the 3x3 grid cells a patch feature averages."""
    def span(i: int, cells: int, pixels: int) -> Tuple[int, int]:
        lo = int(np.floor(max(i - 1, 0) * pixels / cells))
        hi = int(np.ceil(min(i + 2, cells) * pixels / cells))
        return lo, hi - lo

    y, h = span(gy, grid[0], shape[0])
    x, w = span(gx, grid[1], shape[1])
    return [x, y, w, h]


class PatchcoreCnnDetector(RefinedLocalization, VisualAnomalyDetectorBase):
    COMPARES = "nearest"
    METADATA = VisualMethodMetadata(
        id="patchcore_cnn",
        category="deep",
        name_ja="PatchCore (CNN 特徴)",
        name_en="PatchCore (CNN features)",
        tag_ja="高精度・位置ズレに強い",
        tag_en="High accuracy, tolerates shifts",
        summary_ja="ImageNet で学習済みの CNN (ResNet18) の中間特徴をパッチ単位でメモリバンクに保存し、最近傍距離で欠陥を検出。",
        summary_en="Stores patch features from an ImageNet-pretrained CNN (ResNet18) in a memory bank and scores patches by nearest-neighbour distance.",
        algorithm_ja=(
            "画像を長辺 input_size 画素に拡大し、ResNet18 の layer2 (1/8) と layer3 (1/16、拡大して合わせる) の特徴を連結した "
            "384 次元ベクトルを 3×3 の近傍で平均してパッチ特徴にします。正常画像のパッチから、互いに最も離れたものを順に選ぶ"
            "貪欲法 (コアセット) で 1 割 (最大 4096 個) を選んでメモリバンクとし、"
            "各テストパッチから最近傍の正常パッチまでの距離を異常度とします。"
            "CNN の特徴は周囲の広い範囲を見ているため、小さな欠陥でも周りのパッチまで距離が上がり、山の裾が広がります。"
            "そこで各パッチの距離に「近傍 (3×3 パッチ) の最大値に対する比」を掛けて裾を弱め、欠陥の位置を絞ります。"
            "距離マップを元の解像度に拡大してガウスぼかしをかけ、正常パッチどうしの距離分布 (別の画像の最近傍) で 0〜1 に正規化します。"
            "Apple Silicon では GPU (MPS) で計算します。"
            "それでも数画素の欠陥は実物より広く出るので、" + "学習時に、学習画像の 2 割に疑似欠陥 (画像の別の場所の小片を色をずらして貼ったもの。部品のある画像では部品の上) を作り、残りで学習したモデルで、画素単位の手法 (PCA パッチ再構成・PaDiM-Lite・画素 Z スコア) で検出領域を絞ったときの IoU を比べます。いちばん良い手法 (どれも絞らないより良くなければ絞らない) を選び、判定はそのまま、検出した各領域をその手法も異常とした画素だけに絞って表示します (その画素がない領域はそのまま)。"
        ),
        algorithm_en=(
            "Upscales the image to input_size on the long side, concatenates ResNet18 layer2 (1/8) and upsampled layer3 (1/16) "
            "features into 384-d vectors and averages them over a 3x3 neighbourhood. A greedy k-center coreset keeps 10 % of the "
            "normal patches (at most 4096) as the memory bank; a test patch scores its distance to the nearest bank patch. "
            "A CNN feature sees a wide neighbourhood, so even a small defect raises the distance of the patches around it; "
            "each distance is multiplied by its ratio to the highest distance among its 3x3 neighbours to cut those slopes "
            "and tighten the defect region. The distance map is upsampled, Gaussian-smoothed and normalized by the distribution of "
            "normal-to-other-normal-image distances. Runs on the Apple Silicon GPU (MPS). "
            "Defects of a few pixels still come out larger than they are, so: When fitting, synthetic defects (a small piece of the image pasted elsewhere with its colour shifted, on the part when there is one) are put into a fifth of the training images, and models fitted on the rest compare the IoU of the detected regions narrowed by a pixel-level method (PCA patch reconstruction, PaDiM-Lite, pixel z-score). The best one is chosen (none unless it beats the regions as they are); the verdict stays, and each detected region is shown narrowed to the pixels that method also flags (kept whole when it flags none)."
        ),
        pros_ja=["向きや位置が多少ばらついても、形や質感の違いを捉えやすい", "MVTec AD などで高精度な教師なし外観検査の代表手法", "学習は特徴の保存だけで速い"],
        pros_en=["Robust to moderate pose / position changes; sees shape and texture", "State-of-the-art paradigm on MVTec AD", "Training only stores features, so it is fast"],
        cons_ja=["PyTorch と学習済み重み (約45MB) が必要", "画像を拡大して CNN に通すため、解像度が低いと細かい欠陥は見えにくい", "CNN の見る範囲が広いので、数画素の欠陥は実物より広い領域として検出されやすい", "正常画像の枚数に比例してメモリと推論時間が増える"],
        cons_en=["Needs PyTorch and pretrained weights (~45 MB)", "Small defects can vanish at low analysis resolution", "The wide receptive field makes a defect of a few pixels show up larger than it is", "Memory and inference time grow with the number of normal images"],
        default_params={
            "input_size": 256,
            "coreset_ratio": 0.1,
            "coreset_max": 4096,
            "sharpen_radius": 1,
            "sharpen_power": 1.0,
            "headroom": 2.0,
            "ref_samples": 4096,
            "seed": 0,
            "refine": True,
        },
    )

    # --- features -----------------------------------------------------------

    def _input_shape(self, h: int, w: int) -> Tuple[int, int]:
        return input_shape(h, w, int(self.params["input_size"]))

    def _features(self, images: np.ndarray):
        """(N, H, W, 3) images in [0, 1] -> (N, h/8, w/8, 384) patch features on the device."""
        return cnn_features(images, int(self.params["input_size"]))

    # --- memory bank ----------------------------------------------------------

    @staticmethod
    def _min_dist(queries, bank, owner_q=None, owner_b=None):
        """Distance from each query row to its nearest bank row.

        With ``owner_q`` / ``owner_b`` (image index per row), bank rows of the
        query's own image are ignored.
        """
        import torch
        out = []
        b2_all = (bank * bank).sum(1)
        for qs in range(0, len(queries), QUERY_CHUNK):
            q = queries[qs:qs + QUERY_CHUNK]
            q2 = (q * q).sum(1, keepdim=True)
            best = torch.full((len(q),), float("inf"), device=q.device)
            for start in range(0, len(bank), BANK_CHUNK):
                b = bank[start:start + BANK_CHUNK]
                d2 = q2 + b2_all[start:start + BANK_CHUNK][None, :] - 2.0 * q @ b.T
                if owner_q is not None:
                    same = owner_q[qs:qs + QUERY_CHUNK, None] == owner_b[None, start:start + BANK_CHUNK]
                    d2 = d2.masked_fill(same, float("inf"))
                best = torch.minimum(best, d2.min(dim=1).values)
            out.append(best)
        return torch.cat(out).clamp_min(0).sqrt()

    def _coreset(self, patches):
        """Rows of ``patches`` (all training patches, flattened) kept in the memory bank."""
        import torch
        total = len(patches)
        ratio = float(self.params["coreset_ratio"])
        if ratio >= 1.0:
            return torch.arange(total, device=patches.device)
        size = max(1, min(int(round(total * ratio)), int(self.params["coreset_max"])))
        gen = torch.Generator().manual_seed(int(self.params["seed"]))
        proj = torch.randn(patches.shape[1], PROJECTION_DIM, generator=gen).to(patches.device)
        first = int(torch.randint(total, (1,), generator=gen))
        return greedy_coreset(patches @ (proj / PROJECTION_DIM ** 0.5), size, first)

    def _fit_bank(self, patches, owners, bank_rows) -> "PatchcoreCnnDetector":
        """Memory bank = ``patches[bank_rows]``; score scale from training patches.

        ``patches`` are the flattened training patches, ``owners`` the training
        image of each row. The reference distance of a sampled patch is its
        distance to the nearest bank patch of *another* image.
        """
        import torch
        self.bank_ = patches[bank_rows]
        self.owner_ = owners[bank_rows]
        self.rows_ = bank_rows  # where each bank patch comes from: image * (gh * gw) + cell
        rng = np.random.default_rng(int(self.params["seed"]))
        total = len(patches)
        take = min(int(self.params["ref_samples"]), total)
        rows = torch.as_tensor(np.sort(rng.choice(total, size=take, replace=False)), device=patches.device)
        if len(torch.unique(owners)) > 1:
            ref = self._min_dist(patches[rows], self.bank_, owners[rows], self.owner_)
        else:
            # One image: nearest *other* patch of the same image.
            ref = torch.cdist(patches[rows], patches).topk(2, largest=False).values[:, 1]
        self.scale_ = ScoreScale.fit([ref.float().cpu().numpy()], float(self.params["headroom"]))
        return self

    def _fit_features(self, feats) -> "PatchcoreCnnDetector":
        """Build the memory bank and the score scale from (N, h, w, C) training features."""
        import torch
        n, gh, gw, c = feats.shape
        patches = feats.reshape(-1, c)
        owners = torch.arange(len(patches), device=patches.device) // (gh * gw)
        return self._fit_bank(patches, owners, self._coreset(patches))

    def _maps_from_features(self, grids, shape: Tuple[int, int]) -> List[np.ndarray]:
        """Normalized maps at ``shape`` from (N, h, w, C) feature grids (several images per GPU call)."""
        import torch.nn.functional as F
        n, gh, gw, c = grids.shape
        d = self._min_dist(grids.reshape(-1, c), self.bank_).reshape(n, 1, gh, gw)
        d = sharpen(d, int(self.params["sharpen_radius"]), float(self.params["sharpen_power"]))
        up = F.interpolate(d, size=shape, mode="bilinear", align_corners=False)[:, 0]
        raws = up.float().cpu().numpy()
        sigma = max(4.0 * max(shape) / float(self.params["input_size"]), 0.5)
        return [self.scale_.apply(gaussian_filter(raw, sigma=sigma)) for raw in raws]

    # --- VisualAnomalyDetectorBase -------------------------------------------

    def fit(self, normal_images: np.ndarray):
        cached = getattr(self, "_cached_features", None)
        self._cached_features = None
        if cached is not None and cached[0] is normal_images:
            import torch
            feats, core = cached[1], cached[2]
            n, gh, gw, c = feats.shape
            patches = feats.reshape(-1, c)
            owners = torch.arange(len(patches), device=patches.device) // (gh * gw)
            return self._fit_bank(patches, owners, core)
        return self._fit_features(self._features(normal_images))

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return self._maps_from_features(self._features(image[None]), image.shape[:2])[0]

    def anomaly_maps(self, images: np.ndarray) -> List[np.ndarray]:
        """All maps with batched CNN and distance passes (much faster than one by one)."""
        images = np.asarray(images)
        if len(images) == 0:
            return []
        feats = self._features(images)
        maps: List[np.ndarray] = []
        step = max(1, QUERY_CHUNK // (feats.shape[1] * feats.shape[2]))
        for start in range(0, len(images), step):
            maps.extend(self._maps_from_features(feats[start:start + step], images.shape[1:3]))
        return [np.clip(np.nan_to_num(m, nan=0.0), 0.0, 1.0) for m in maps]

    def nearest_normal(
        self, images: np.ndarray, maps: Sequence[np.ndarray]
    ) -> List[Optional[Dict[str, Any]]]:
        import torch
        peaks = [peak_position(m) for m in maps]
        out: List[Optional[Dict[str, Any]]] = [None] * len(peaks)
        found = [i for i, p in enumerate(peaks) if p is not None]
        if not found:
            return out
        images = np.asarray(images)
        shape = images.shape[1:3]
        feats = self._features(images[found])
        grid = (int(feats.shape[1]), int(feats.shape[2]))
        cells = [(peaks[i][0] * grid[0] // shape[0], peaks[i][1] * grid[1] // shape[1]) for i in found]  # type: ignore[index]
        queries = torch.stack([feats[k, gy, gx] for k, (gy, gx) in enumerate(cells)])
        # Same squared distance as ``_min_dist``.
        d2 = (self.bank_ * self.bank_).sum(1)[None, :] - 2.0 * queries @ self.bank_.T
        rows = self.rows_[d2.argmin(dim=1)].cpu().tolist()
        for i, (gy, gx), row in zip(found, cells, rows):
            index, cell = divmod(int(row), grid[0] * grid[1])
            out[i] = {
                "index": index,
                "box": cell_box(*divmod(cell, grid[1]), grid, shape),
                "at": cell_box(gy, gx, grid, shape),
            }
        return out

    def _held_out_maps(self, normal_images: np.ndarray, folds: List[np.ndarray]) -> List[np.ndarray]:
        """Score maps of held-out images; the CNN and the coreset run once for all folds.

        Each fold's memory bank is the full coreset minus the rows of the held-out
        images (an approximation of re-selecting it; identical without a coreset).
        """
        import torch
        feats = self._features(normal_images)
        n, gh, gw, c = feats.shape
        patches = feats.reshape(-1, c)
        owners = torch.arange(len(patches), device=patches.device) // (gh * gw)
        core = self._coreset(patches)
        maps: List[np.ndarray] = []
        for held in folds:
            held_t = torch.as_tensor(np.asarray(held), device=patches.device)
            in_fold = torch.isin(owners, held_t)
            fold = type(self)(self.params)
            fold._fit_bank(patches[~in_fold], owners[~in_fold], _keep_rows(core, in_fold))
            maps.extend(fold._maps_from_features(feats[held_t], normal_images.shape[1:3]))
        self._cached_features = (normal_images, feats, core)  # reused by the final fit()
        return maps

    def __getstate__(self) -> Any:  # pragma: no cover - not pickled in normal use
        state = dict(self.__dict__)
        state.pop("_cached_features", None)
        return state


def _keep_rows(rows, dropped):
    """``rows`` (indices into all patches) without the dropped ones, renumbered for the kept patches."""
    import torch
    new_index = torch.cumsum((~dropped).long(), 0) - 1
    return new_index[rows[~dropped[rows]]]
