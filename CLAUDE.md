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
2. Keep bilingual (`ja` / `en`) `METADATA` (`name`, `summary`, `algorithm`, `pros`, `cons`, `default_params`) in every method.
3. Always return normalized anomaly score maps (`0.0` to `1.0`, higher = more anomalous).
4. Never commit model weights (`*.pt`, `*.onnx`), secrets, or confidential factory images.
5. Run `make test-py` (`.venv/bin/python -m pytest`) before updating `TASKS.md`.
