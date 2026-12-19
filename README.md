# Kizuki-Vision (気づき-Vision)

工場の製品画像を用いた**教師なし外観検査・異常検知 PoC & 初心者教育ツール**（macOS / Tauri v2 + TypeScript + Rust + Python）。

![Kizuki-Vision GUI Preview](docs/gui_preview.png)

## 主な特徴
- **12種類の教師なし画像異常検知手法** (`methods/`): 手法ごとに1ファイルで分離し、追加・差し替えが容易
- **3カラム可視化**: 入力画像 → 異常度ヒートマップ → 検出バウンディングボックス
- **初心者向け解説**: 日英 (`ja` / `en`) の概要・アルゴリズム・メリット・デメリットを保持
- **閾値・最小欠陥面積の調整**: 自動算出後にユーザーがスライダーで調整し、再学習なしで影響を即時確認
- **合成サンプル 6 種** (`samples/`): 易しい 3 種 (`PCB-Solder` / `Casting-Crack` / `Bearing-Surface`) と、手法差が出る難しめの 3 種 (`PCB-Trace` / `Metal-Scratch` / `Fabric-Weave`、`make samples` で再生成、正解マスク `ground_truth/` 付き)
- **手法比較 CLI** (`methods/compare.py`): 判定の正解率に加え、閾値に依存しない画像 AUROC、正解マスクがあれば画素 AUROC と欠陥領域の IoU を出力
- **TDD & `pyproject.toml` 設定済み**: `make test-py` でパスエラーなく実行可能

## クイックスタート (macOS)
```bash
make setup-py
make test-py
make compare   # 全サンプル × 全手法の比較表 (正解率・画像/画素 AUROC・IoU)
npm install
make dev
```

## リポジトリ
`git@github.com:Toshiaki0315/kizuki-vision.git`
