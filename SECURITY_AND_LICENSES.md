# セキュリティ & ライセンス確認チェックリスト

GitHub (`git@github.com:Toshiaki0315/kizuki-vision.git`) へアップロードする前に確認してください。
- [ ] 実工場の製品画像・機密図面が `samples/` に混入していないこと（本リポジトリは合成画像のみ）
- [ ] `.env`、DB認証情報、APIキー、学習済み巨大モデルが除外されていること
- [ ] Secret scanning / Push protection を有効化すること

主な想定ライセンス:
- `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `pillow`: BSD-3-Clause / HPND
- `pytest`, `typescript`, `vite`, `vitest`: MIT / Apache-2.0
- `tauri`, `serde`: MIT / Apache-2.0
- オプション追加: `torch` (BSD-3-Clause), `opencv-python` (MIT/Apache-2.0)
