# TASKS.md - Kizuki-Vision Roadmap

## Phase 0: 初期環境セットアップ (Done)
- [x] フォルダ構成作成 (`methods/`, `samples/`, `tests/`, `src/`, `src-tauri/`, `docs/`)
- [x] GUI 想定画像 (`docs/gui_preview.png`)
- [x] 12種類の教師なし画像異常検知スクリプト (`methods/*.py`)
- [x] サンプル合成画像 (`samples/基板はんだ`, `samples/鋳物ひび割れ`, `samples/ベアリング表面`)
- [x] `pyproject.toml` + `tests/test_methods.py`

## Phase 1: Python エンジン検証
- [x] `make setup-py && make test-py` の全通過確認 (324 tests, coverage 99%)
- [x] 自動閾値キャリブレーション (`VisualAnomalyDetectorBase.calibrate`) を CLI に接続
- [ ] PyTorch / MPS 対応の PaDiM / PatchCore 本格実装 (TDD)
- [x] 複数手法一括比較 CLI (`methods/compare.py`, `ok_`/`ng_` ファイル名で正解率算出)
- [x] 自動閾値の過学習対策: `fit_calibrate` で leave-one-out / k-fold キャリブレーション (CLI 既定 `--calibration loo`)
- [x] `isolation_forest_patch` / `color_hist_diff` / `mahalanobis_global` の全件 NG 傾向 (原因は散在ノイズ画素の合計面積で NG 判定していたこと → 連結成分化で解消)
- [x] 学習画像が少ない時 `pixel_zscore` の LOO 閾値が上限 0.99 に張り付く問題 (画像全体の分散への縮小推定 + 8bit 量子化幅の下限)
- [x] `padim_lite` にも同じ縮小推定を展開 (`base.shrunk_pixel_std` に共通化、撮像ノイズに依らず閾値が安定)
- [ ] `padim_lite` を本来の PaDiM らしくパッチ単位特徴 + 全共分散に拡張 (現状は画素単位 RGB の対角距離)
- [x] `extract_bboxes` を連結成分ごとの複数 BBox に対応 (8近傍、最小欠陥面積は成分単位、各 BBox に `max_score`)
- [x] 手法差が出る難しめの合成サンプル追加 (`tools/make_samples.py`: `基板配線` / `金属キズ` / `織物`、位置ランダム・照明ムラ・正解マスク付き)。正解率 0.40〜0.80 に分散
- [x] 固定 `scale` を学習データ基準の正規化 `base.ScoreScale` (中央値→0、99%点→1/headroom) に置換 (`gmm_color`, `patchcore_lite`, `local_variance`, `color_hist_diff`)。`patchcore_lite` は KD-tree 探索に変更しメモリ使用を削減
- [ ] 残る閾値張り付き: `local_variance` は学習3枚の易しいサンプルで 0.99、`patchcore_lite` は `織物` (学習10枚) で 0.99 (正常画像20枚程度で安定)
- [ ] 残り8手法 (`edge_diff`, `ssim_diff`, `fft_residual`, `pca_patch`, `isolation_forest_patch`, `mahalanobis_global`, `padim_lite`, `pixel_zscore`) も `ScoreScale` へ統一するか検討
- [ ] `織物` の糸切れ・シミは全手法で未検出 → 本格 PaDiM / PatchCore (CNN 特徴) の評価対象
- [x] `compare` に画像 AUROC・画素 AUROC・IoU を追加 (`--gt-dir`、既定は `<test-dir>/../ground_truth`)
- [x] 自動閾値を判定ルールと一致する「領域スコア」基準に変更 (`base.region_score`: 最小欠陥面積以上の領域が残る最大閾値。閾値 = 学習外の正常画像の領域スコアの最大値)。別シードの大きな検証セット (正常40枚+欠陥30枚×3種×12手法) でバランス正解率 0.667→0.684、最悪の誤検出率 0.425→0.20。最適閾値でも 0.744 で、閾値で取り戻せる余地は小さい
- [ ] 新しい閾値規則の弱点: 学習外の正常画像に1枚でも外れ値があると閾値が上がる (`patchcore_lite` は 0.99 に張り付きやすい)。学習3枚の易しいサンプルでは `color_hist_diff` / `isolation_forest_patch` に誤検出が1枚ずつ出る。許容誤検出率 (分位点) をパラメータ化するか検討
- [ ] 閾値規則の検証スクリプト (大きな検証セットでの比較) を `tools/` に正式化

## Phase 2: Tauri v2 GUI
- [x] Python エンジンの常駐サーバー (`methods/gui_server.py`: 標準入出力の JSON Lines、学習済みモデルを手法×データセットでキャッシュ)
- [x] Rust から Python を起動・中継する `engine_request` コマンド (`src-tauri/src/engine.rs`、異常終了時は次の要求で再起動)
- [x] 3カラム画像ビュー (入力 / 異常度ヒートマップ / 検出結果 = 欠陥領域 + BBox + 正解マスク輪郭)
- [x] 閾値・最小欠陥面積スライダーの即時反映 (判定ロジックを TS に移植し、Python と同じ結果になることを `src/lib/__fixtures__/parity.json` で検証。最小欠陥面積を変えると自動閾値も学習外の正常マップから再計算)
- [x] 手法解説パネル (ja / en 切替、選択は保存)
- [x] データセット全体の正解率・検出率・誤検出率・平均 IoU を現在の設定で表示
- [x] Python 環境が無い・足りないときは、アプリが起動時に検出してセットアップ用スクリプト `scripts/setup_python.sh` の実行を案内する (理由・コマンドのコピー・「もう一度確認」)。システムの `python3` への暗黙の切り替えは廃止
- [ ] 配布用 `.app` / `.dmg` は Python 環境を同梱していない (ビルドしたリポジトリの `.venv` を使う)。他の Mac で動かすには Python ランタイムの同梱 (例: PyInstaller でサイドカー化) が必要
- [x] 手法比較パネル: 全手法を一括解析し、各手法の自動閾値 (現在の最小欠陥面積) での AUROC・正解率・検出率・誤検出率・IoU・閾値・学習/推論時間を表示。列ヘッダーで並べ替え、行クリックで手法を切替。解析結果は TS 側でキャッシュ (`src/lib/results.ts`)
- [x] 比較表と評価パネルに画素 AUROC を追加。閾値に依らないのでエンジンが解析時に `make compare` と同じ関数 (`compare.pixel_auroc`) で計算して返す (正解マスクの無いデータセットは「—」)。`compare.auroc` は sklearn と同値のまま、正常側だけをソートして二分探索する方式に変更 (`ネジ検査` 128 の約245万画素で 0.18秒)
- [x] 任意フォルダのデータセットを開く (「フォルダを開く…」でデータセット自体またはそれを並べたフォルダを選択。開いたフォルダは記憶し、次回起動時に復元。「一覧から外す」で削除)
- [x] 元画像の縦横比で表示 (解析は正方形に縮小するが、表示は元の比率に戻す)
- [x] ネジ検査データセット `samples/ネジ検査` (`tools/make_screws.py`、`make screws`): 320×240、学習 正常100 / 評価 正常50 + 欠陥5種×30 = 300枚、正解マスク付き。欠陥はバリ・欠損/潰れ/曲がり/十字穴つぶれ・サビ/油汚れ・メッキ違い (真鍮/黒/青/虹色)・形違い (六角/トルクス/頭なし/長すぎ)。正常品も横・斜め・立てた状態・真上と向きがバラバラ。約40MB のため git 管理外
- [ ] `ネジ検査` は向きが揃っていないため、現行12手法の画像 AUROC はほぼ偶然 (0.42〜0.65、最良 PaDiM-Lite 0.651)。向きに依らない手法 (CNN 特徴の PatchCore、位置合わせの前処理など) の比較題材にする
- [x] 解析解像度の選択 (長辺 64 / 96 / 128 / 160 px、縦横比は維持。320×240 を 128 で解析すると 128×96)。最小欠陥面積は同じ実寸になるよう解像度に合わせて換算し、選択は保存。`ネジ検査` の画像 AUROC は解像度を上げてもほぼ変わらず (PaDiM-Lite 64: 0.673 / 128: 0.623)、向きのばらつきが支配的
- [x] 解析結果の転送量削減: 異常度マップを 16bit バイナリ (base64)、マスクを 8bit バイナリで送信。`ネジ検査` 64 で1手法あたり約13MB→4.2MB
- [x] 高解像度の全手法比較の高速化: `ネジ検査` の全手法比較 (GUI 上の所要時間) が 128 で 89.9秒→12.4秒、64 で 4.7秒。結果は変更前と同一
  - PatchCore-Lite の学習: 他画像の最近傍パッチ距離を、画像ごとの探索木 (100本) ではなく1本の木の k 近傍探索で求める (約10倍速)
  - エンジン: 読み込んだ画像・正解マスク・表示用 PNG をデータセット×解像度ごとに使い回す (ファイルの更新日時・サイズで変更を検知し、最大2件保持)
  - エンジンを最大3プロセス同時に動かし、全手法比較は3手法ずつ並行して解析 (`KIZUKI_ENGINE_WORKERS` で 1〜8 に変更可。1手法ずつの操作は常に1つ目のプロセスを使うので学習済みモデルのキャッシュが効く)
  - 画面側: 自動閾値の計算を「スコアの高い画素から順に連結領域を合流させる」1回の走査に変更 (正常画像100枚・128×96 で 560ms→29ms)。比較表の行は手法×最小欠陥面積ごとにキャッシュし、解析が1つ終わるたびに表全体を計算し直さない
