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
make dev       # デスクトップアプリを開発モードで起動 (初回は npm install も実行)
```

## アプリのビルド (macOS)
前提: Node.js、Rust (`cargo`)、Xcode Command Line Tools。

| コマンド | 内容 | 出力先 |
|---|---|---|
| `make dev` | Vite 開発サーバー + Tauri ウィンドウをホットリロードで起動 | — |
| `make app` | リリース版 `.app` をビルド (アドホック署名、署名を検証) | `src-tauri/target/release/bundle/macos/Kizuki-Vision.app` |
| `make dmg` | 配布用 `.dmg` インストーラーをビルド (中の `.app` もアドホック署名) | `src-tauri/target/release/bundle/dmg/` |

**署名**: アドホック証明書で署名します (`src-tauri/tauri.conf.json` の `bundle.macOS.signingIdentity: "-"`)。Tauri が `.app` 全体 (Info.plist・リソースを含む) を Hardened Runtime 付きで署名するため、Apple Developer アカウントは不要です。
- ビルドした Mac ではそのまま起動できます。
- 他の Mac では Gatekeeper にブロックされます。受け取った側で「システム設定 → プライバシーとセキュリティ」から許可するか、`xattr -dr com.apple.quarantine /Applications/Kizuki-Vision.app` で隔離属性を外してください。
- `make dmg` は途中で作った `.app` を削除します。`.app` も必要な場合は後から `make app` を実行してください。

## リポジトリ
`git@github.com:Toshiaki0315/kizuki-vision.git`
