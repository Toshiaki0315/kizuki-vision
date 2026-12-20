# Kizuki-Vision (気づき-Vision)

工場の製品画像を用いた**教師なし外観検査・異常検知 PoC & 初心者教育ツール**（macOS / Tauri v2 + TypeScript + Rust + Python）。

![Kizuki-Vision GUI Preview](docs/gui_preview.png)

## 主な特徴
- **12種類の教師なし画像異常検知手法** (`methods/`): 手法ごとに1ファイルで分離し、追加・差し替えが容易
- **3カラム可視化**: 入力画像 → 異常度ヒートマップ → 検出バウンディングボックス
- **初心者向け解説**: 日英 (`ja` / `en`) の概要・アルゴリズム・メリット・デメリットを保持
- **閾値・最小欠陥面積の調整**: 自動算出後にユーザーがスライダーで調整し、再学習なしで影響を即時確認
- **合成サンプル 6 種** (`samples/`): 易しい 3 種 (`基板はんだ` / `鋳物ひび割れ` / `ベアリング表面`) と、手法差が出る難しめの 3 種 (`基板配線` / `金属キズ` / `織物`、`make samples` で再生成、正解マスク `ground_truth/` 付き)
- **手法比較 CLI** (`methods/compare.py`): 判定の正解率に加え、閾値に依存しない画像 AUROC、正解マスクがあれば画素 AUROC と欠陥領域の IoU を出力
- **TDD & `pyproject.toml` 設定済み**: `make test-py` でパスエラーなく実行可能

## クイックスタート (macOS)
```bash
make setup-py  # = bash scripts/setup_python.sh (Python 3.10 以上で .venv を作成)
make test-py
make compare   # 全サンプル × 全手法の比較表 (正解率・画像/画素 AUROC・IoU)
make dev       # デスクトップアプリを開発モードで起動 (初回は npm install も実行)
```

## GUI

`make dev` で開発版、`make app` でビルドしたアプリを起動します。

### データセット

`samples/` 配下のデータセットは自動で一覧に出ます。それ以外の場所にあるデータセットは左上の「フォルダを開く…」で追加します。データセット自体のフォルダ、またはデータセットを並べたフォルダを選べます。追加したフォルダは記憶され、次回起動時も一覧に出ます (「一覧から外す」で削除)。

データセットのフォルダ構成:

```
<データセット名>/
  train/          正常画像のみ (学習用)
  test/           評価画像。ファイル名が ok_ / ng_ で始まると正解として正解率などを計算
  ground_truth/   (任意) 欠陥画像と同名の白黒マスク (白 = 欠陥)。IoU の計算に使用
```

画像は PNG / JPEG / BMP。サイズは自由で、解析時は縦横比を保ったまま「解析解像度 (長辺)」の画素数に縮小します (64 / 96 / 128 / 160 px、既定 64)。解像度を上げると小さな欠陥を捉えやすくなる代わりに、学習・推論と表示に時間がかかります。最小欠陥面積は解像度を変えても同じ実寸になるよう自動で換算します。

ネジ検査データセット (320×240、300枚、約40MB) は次のコマンドで `samples/ネジ検査` に生成します (git 管理外)。

```bash
make screws
```

- 左: `samples/` 配下のデータセット、12手法、評価画像の一覧 (判定 OK/NG と正解との一致 ✓/✗)
- 中央: 入力 / 異常度ヒートマップ / 検出結果 (赤 = 欠陥領域、黄枠 = BBox とその最大スコア、緑の破線 = 正解マスク)
- 右: 異常判定閾値・最小欠陥面積のスライダーと、選択画像の評価値
- 右: 現在の設定でのデータセット全体の正解率・検出率・誤検出率・平均 IoU
- 下左: 手法ガイド (概要・アルゴリズム・長所・短所)
- 下右: 手法比較。「全手法を解析」で12手法を3つずつ並行して解析し (`ネジ検査` を解像度128で約12秒)、各手法をそれぞれの自動閾値で判定した画像 AUROC・画素 AUROC (正解マスクがある場合)・正解率・検出率・誤検出率・IoU・閾値・学習/推論時間を並べます。列ヘッダーで並べ替え、行をクリックするとその手法に切り替わります。最小欠陥面積を変えるとスライダーを離した時点で表も更新されます

学習は手法・データセットを選んだときに1回だけ Python で行い、スライダーの操作は TypeScript 側で即座に再判定します。最小欠陥面積を変えると自動閾値も追従し、閾値を手で動かした後は「自動閾値に戻す」で戻せます。右上のボタンで日本語 / English を切り替えます。

Python エンジンはリポジトリの `.venv/bin/python` で `python -m methods.gui_server` として起動します。起動時に Python と必要なパッケージがそろっているかを確認し (`python -m methods.check_env`)、無ければ画面にセットアップ用スクリプトの実行コマンド (`bash '<リポジトリ>/scripts/setup_python.sh'`) を表示します。ターミナルで実行してから「もう一度確認」を押すと、そのまま使い始められます。スクリプトは Python 3.10 以上を探して `.venv` を作り (見つからなければ Homebrew などでのインストール方法を表示)、`methods/requirements.txt` をインストールして確認します。何度実行しても安全です。場所は環境変数 `KIZUKI_ROOT` (リポジトリ) と `KIZUKI_PYTHON` (インタープリター) で変更できます。エンジンは必要に応じて最大3プロセスまで起動し、全手法比較で並行して使います (`KIZUKI_ENGINE_WORKERS` で 1〜8 に変更可)。

TS の判定ロジックは `methods/base.py` から生成したフィクスチャで Python と一致することを検証しています。`base.py` の判定を変えたら次を実行してフィクスチャを更新してください。

```bash
.venv/bin/python -m tools.gen_ts_parity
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
