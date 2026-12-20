#!/usr/bin/env bash
# Set up the Python environment Kizuki-Vision's analysis engine runs in.
#
#   bash scripts/setup_python.sh        (from anywhere; also `make setup-py`)
#
# Creates <repository>/.venv with a Python >= 3.10, installs
# methods/requirements.txt into it, downloads the pretrained CNN weights into the
# PyTorch cache (`python -m tools.fetch_weights`) and checks the result with
# `python -m methods.check_env`. Safe to run again: an existing, working .venv is
# reused and only updated; one with a missing or too old interpreter is rebuilt.
# Set KIZUKI_SETUP_PYTHON to choose the interpreter that creates the venv.
set -euo pipefail

MIN_MAJOR=3
MIN_MINOR=10
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
REQUIREMENTS="$ROOT/methods/requirements.txt"

say() { printf '\n==> %s\n' "$*"; }
fail() {
  printf '\n[エラー / Error] %s\n' "$*" >&2
  exit 1
}

# Prints the interpreter's version as "major minor", or fails if it is not a Python.
version_of() {
  "$1" -c 'import sys; print(sys.version_info[0], sys.version_info[1])' 2>/dev/null
}

is_new_enough() {
  local v major minor
  v="$(version_of "$1")" || return 1
  read -r major minor <<<"$v"
  [ "$major" -gt "$MIN_MAJOR" ] || { [ "$major" -eq "$MIN_MAJOR" ] && [ "$minor" -ge "$MIN_MINOR" ]; }
}

find_python() {
  local candidates=()
  if [ -n "${KIZUKI_SETUP_PYTHON:-}" ]; then
    candidates=("$KIZUKI_SETUP_PYTHON")
  else
    candidates=(python3.13 python3.12 python3.11 python3.10 python3
      /opt/homebrew/bin/python3 /usr/local/bin/python3)
  fi
  local c path
  for c in "${candidates[@]}"; do
    path="$(command -v "$c" 2>/dev/null)" || continue
    if is_new_enough "$path"; then
      echo "$path"
      return 0
    fi
  done
  return 1
}

say "Kizuki-Vision: Python 環境のセットアップ / setting up the Python environment"
echo "    リポジトリ / repository: $ROOT"

if [ ! -f "$REQUIREMENTS" ]; then
  fail "methods/requirements.txt が見つかりません / not found: $REQUIREMENTS"
fi

if [ -x "$VENV/bin/python" ] && is_new_enough "$VENV/bin/python"; then
  say "既存の .venv を使います / reusing the existing .venv ($("$VENV/bin/python" --version 2>&1))"
else
  if [ -e "$VENV" ]; then
    say "壊れているか古い .venv を作り直します / rebuilding a broken or outdated .venv"
    rm -rf "$VENV"
  fi
  if ! PYTHON="$(find_python)"; then
    fail "Python ${MIN_MAJOR}.${MIN_MINOR} 以上が見つかりません。
    次のどちらかでインストールしてから、もう一度このスクリプトを実行してください。
      - Homebrew:   brew install python@3.13
      - 公式サイト: https://www.python.org/downloads/macos/
    No Python ${MIN_MAJOR}.${MIN_MINOR}+ found. Install it with Homebrew (brew install python@3.13)
    or from python.org, then run this script again."
  fi
  say ".venv を作成します / creating .venv with $PYTHON ($("$PYTHON" --version 2>&1))"
  "$PYTHON" -m venv "$VENV"
fi

say "パッケージをインストールします / installing packages (数分かかることがあります / may take a few minutes)"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$REQUIREMENTS"

say "CNN の学習済み重みを用意します / fetching the pretrained CNN weights (約45MB / ~45 MB)"
if ! (cd "$ROOT" && "$VENV/bin/python" -m tools.fetch_weights); then
  fail "学習済み重みをダウンロードできませんでした。ネットワーク接続を確認して、もう一度実行してください。
    Could not download the pretrained weights; check the network connection and run this script again."
fi

say "インストール結果を確認します / checking the installation"
if ! (cd "$ROOT" && "$VENV/bin/python" -m methods.check_env); then
  fail "必要なパッケージがそろっていません。上のメッセージを確認してください。
    Some packages are still missing; see the messages above."
fi

say "完了しました。アプリの「もう一度確認」を押してください。
    Done. Press \"Check again\" in the app."
