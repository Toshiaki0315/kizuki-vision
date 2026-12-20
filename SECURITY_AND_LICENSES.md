# セキュリティ & ライセンス確認チェックリスト

GitHub (`git@github.com:Toshiaki0315/kizuki-vision.git`) へアップロードする前に確認してください。
- [ ] 実工場の製品画像・機密図面が `samples/` に混入していないこと（本リポジトリは合成画像のみ）
- [ ] `.env`、DB認証情報、APIキー、学習済み巨大モデルが除外されていること
- [ ] Secret scanning / Push protection を有効化すること

主な想定ライセンス:
- `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `pillow`: BSD-3-Clause / HPND
- `pytest`, `typescript`, `vite`, `vitest`: MIT / Apache-2.0
- `tauri`, `serde`: MIT / Apache-2.0
- `torch` / `torchvision` (BSD-3-Clause): PatchCore (CNN 特徴) で使用
- ResNet18 の ImageNet 学習済み重み (torchvision 配布、BSD-3-Clause): セットアップ時に PyTorch のキャッシュへダウンロードし、リポジトリには含めない (`*.pth` は `.gitignore` 済み)
- オプション追加: `opencv-python` (MIT/Apache-2.0)
