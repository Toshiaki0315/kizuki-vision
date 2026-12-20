# CLAUDE.md - Kizuki-Vision Project Instructions

## Project Overview
- **App Name**: Kizuki-Vision (気づき-Vision)
- **Repository**: `git@github.com:Toshiaki0315/kizuki-vision.git`
- **Target OS**: macOS (Apple Silicon)
- **Stack**: Tauri v2, TypeScript, Rust, Python
- **Languages**: Japanese (`ja`) & English (`en`)
- **Process**: Strict TDD (Red → Green → Refactor), targeting 90%+ unit test coverage.

## Rules
1. One visual anomaly detection method per file in `methods/`, subclassing `VisualAnomalyDetectorBase` (`methods/base.py`).
2. Keep bilingual (`ja` / `en`) `METADATA` (`name`, `tag`, `summary`, `algorithm`, `pros`, `cons`, `default_params`) in every method.
3. Always return normalized anomaly score maps (`0.0` to `1.0`, higher = more anomalous).
4. Never commit model weights (`*.pt`, `*.onnx`), secrets, or confidential factory images.
5. Run `make test-py` (`.venv/bin/python -m pytest`) before updating `TASKS.md`.
6. **ユーザーに見える文章はすべて日本語で書く** (ユーザーは英語を読めません)。対象: 最終的な返答、作業途中の短い経過報告、質問、提案、タスク一覧、コマンドの説明 (Bash の description)。英語の文を1文でも混ぜない。例外はコード・識別子・コード内のコメントと docstring (英語のまま) と、コマンドや出力の引用だけ。コミットメッセージも日本語で書く。画面に表示される考えている途中の文 (思考の過程) も日本語で書く。この規則は、全体設定 (~/.claude/CLAUDE.md) の「コミットメッセージ・PR の本文は英語」より優先する。
   - All user-facing text must be in Japanese: final replies, interim progress notes, questions, proposals, task lists and command descriptions. Only code, identifiers, in-code comments/docstrings and quoted output stay in English. Commit messages are Japanese. Visible reasoning (thinking) is Japanese too. This rule overrides the global ~/.claude/CLAUDE.md rule that commit messages and PR bodies are English.
