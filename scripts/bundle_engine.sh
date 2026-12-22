#!/usr/bin/env bash
# Build the self-contained analysis engine that `make app` / `make dmg` put
# inside Kizuki-Vision.app (Contents/Resources/engine), so the app runs on a Mac
# without this repository or a Python setup:
#
#   engine/python/    a relocatable CPython (uv's python-build-standalone build),
#                     the same minor version as .venv, with .venv's packages
#                     minus the test tools and what the engine never loads
#                     (checked by running every method: methods/self_test.py)
#   engine/methods/   the analysis code (methods/*.py)
#   engine/samples/   the sample datasets committed to git
#   engine/torch/     the pretrained CNN weights (TORCH_HOME)
#
#   bash scripts/bundle_engine.sh          (also run by scripts/package_app.sh)
#
# Needs a working .venv (make setup-py) and uv (https://docs.astral.sh/uv/),
# which downloads the relocatable CPython the first time (about 20 MB).
# Overrides, mainly for tests:
#   KIZUKI_BUNDLE_OUT          output folder (default src-tauri/target/engine-bundle)
#   KIZUKI_BUNDLE_PYTHON_HOME  a relocatable Python install to copy instead of uv's
#   KIZUKI_BUNDLE_SITE         site-packages to copy (default: .venv's); its
#                              lib/pythonX.Y parent sets the Python version
#   KIZUKI_BUNDLE_WEIGHTS      the weights file (default: where setup_python.sh put it)
#   KIZUKI_BUNDLE_SKIP_CHECK=1 skip starting the engine at the end
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${KIZUKI_BUNDLE_OUT:-$ROOT/src-tauri/target/engine-bundle}"
VENV_PY="$ROOT/.venv/bin/python"

say() { printf '==> %s\n' "$*"; }
fail() {
  printf '[エラー / Error] %s\n' "$*" >&2
  exit 1
}

need_venv() {
  [ -x "$VENV_PY" ] || fail ".venv がありません。先に make setup-py を実行してください / no .venv: run make setup-py first"
}

# Packages from the tested environment.
SITE="${KIZUKI_BUNDLE_SITE:-}"
if [ -z "$SITE" ]; then
  need_venv
  SITE="$("$VENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
fi
[ -d "$SITE" ] || fail "site-packages が見つかりません / not found: $SITE"
VERSION="$(basename "$(dirname "$SITE")")"
VERSION="${VERSION#python}"
[[ "$VERSION" =~ ^3\.[0-9]+$ ]] || fail "Python のバージョンが分かりません / cannot tell the Python version of $SITE"

# A Python that keeps working when moved into the app.
PYHOME="${KIZUKI_BUNDLE_PYTHON_HOME:-}"
if [ -z "$PYHOME" ]; then
  command -v uv >/dev/null || fail "uv が必要です / uv is needed: https://docs.astral.sh/uv/"
  say "Python $VERSION (relocatable) / 移動しても動く Python $VERSION"
  uv python install "$VERSION" >/dev/null
  exe="$(uv python find --managed-python "$VERSION")"
  PYHOME="$(cd "$(dirname "$exe")/.." && pwd)"
fi
[ -d "$PYHOME/bin" ] || fail "Python が見つかりません / not a Python install: $PYHOME"
# The real folder: uv's cpython-3.13-... is a link to cpython-3.13.N-..., and cp -R would
# copy only the link (the steps below would then change uv's own Python).
PYHOME="$(cd "$PYHOME" && pwd -P)"

WEIGHTS="${KIZUKI_BUNDLE_WEIGHTS:-}"
if [ -z "$WEIGHTS" ]; then
  need_venv
  WEIGHTS="$(cd "$ROOT" && "$VENV_PY" -c 'from methods.check_env import weights_path; print(weights_path())')"
fi
[ -f "$WEIGHTS" ] || fail "学習済み重みがありません。make setup-py を実行してください / weights missing ($WEIGHTS): run make setup-py"

say "出力先 / output: $OUT"
rm -rf "${OUT:?}"
mkdir -p "$OUT"
# -R keeps the install's symlinks (bin/python3 -> python3.X) as links.
cp -R "$PYHOME" "$OUT/python"
PY="$OUT/python/bin/python3"
GOT="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$GOT" = "$VERSION" ] || fail "Python $GOT ですが、パッケージは $VERSION 用です / Python $GOT, packages are for $VERSION"

# Parts the engine never uses.
STDLIB="$OUT/python/lib/python$VERSION"
rm -rf "$OUT/python/include" "$OUT/python/share" "$STDLIB/test" "$STDLIB/idlelib" "$STDLIB/turtledemo" \
  "$STDLIB/tkinter" "$STDLIB/ensurepip" "$OUT/python/BUILD" "$OUT/python/lib/pkgconfig"
find "$STDLIB" -maxdepth 1 -name 'config-*' -type d -exec rm -rf {} +
# EXTERNALLY-MANAGED (uv's builds) would only stop pip; nothing is installed with pip here.
rm -f "$STDLIB/EXTERNALLY-MANAGED"

say "パッケージ / packages"
DEST="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
mkdir -p "$DEST"
# Left out: test tools, the packages' own test suites, and packages the engine
# never loads (installers, the syntax highlighter, networkx for torch.compile).
rsync -a \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'pip' --exclude 'pip-*' \
  --exclude 'pytest*' --exclude '_pytest' --exclude 'py.py' \
  --exclude 'coverage*' --exclude '*coverage.pth' --exclude 'pytest_cov*' \
  --exclude 'pluggy*' --exclude 'iniconfig*' \
  --exclude 'setuptools*' --exclude '_distutils_hack' --exclude 'distutils-precedence.pth' \
  --exclude 'pygments*' --exclude 'networkx*' \
  --exclude 'tests/' --exclude 'test/' \
  --exclude 'torch/include' --exclude 'torch/share' \
  "$SITE/" "$DEST/"
# The Python install's own installers.
rm -rf "${DEST:?}"/pip "${DEST:?}"/pip-*.dist-info "${DEST:?}"/setuptools "${DEST:?}"/setuptools-*.dist-info

# Debug symbols are a fifth of the libraries (libtorch_cpu: 377 -> 296 MB). Stripping
# breaks their signatures, so they are signed again (ad hoc) right away.
if command -v strip >/dev/null && command -v codesign >/dev/null; then
  say "デバッグ情報を除く / stripping debug symbols"
  find "$OUT/python" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | xargs -0 strip -x -S 2>/dev/null || true
  find "$OUT/python" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 |
    xargs -0 -n 200 codesign --force --sign - --timestamp=none 2>/dev/null
fi

say "解析コード・サンプル・学習済み重み / code, samples, weights"
mkdir -p "$OUT/methods" "$OUT/torch/hub/checkpoints"
cp "$ROOT"/methods/*.py "$OUT/methods/"
if git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  # Only what is committed: generated datasets (make screws) stay out.
  git -C "$ROOT" ls-files -z -- samples | rsync -a --from0 --files-from=- "$ROOT/" "$OUT/"
fi
mkdir -p "$OUT/samples"
cp "$WEIGHTS" "$OUT/torch/hub/checkpoints/"

# The app is signed: nothing may be written into it later, so compile now.
# Unchecked: package_app.sh copies the engine, which changes the .py times, and
# Python would ignore (and never rewrite) .pyc files that go by those times.
"$PY" -m compileall -q -j 0 --invalidation-mode unchecked-hash "$OUT/methods" "$STDLIB" >/dev/null 2>&1 || true

if [ -z "${KIZUKI_BUNDLE_SKIP_CHECK:-}" ]; then
  say "確認 / check"
  run() {
    (cd "$OUT" && env -i HOME="$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin TORCH_HOME="$OUT/torch" \
      PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$@")
  }
  run -m methods.check_env >/dev/null || fail "同梱した環境の確認に失敗しました / the bundled environment check failed: $(run -m methods.check_env)"
  echo '{"id": 1, "cmd": "ping"}' | run -m methods.gui_server | grep -q '"ok": true' ||
    fail "同梱したエンジンが応答しません / the bundled engine does not answer"
  # Every method once on a committed sample: nothing it needs was left out.
  if [ -d "$OUT/samples/基板配線" ]; then
    run -m methods.self_test samples/基板配線 >"$OUT.selftest" 2>&1 ||
      fail "同梱したエンジンで動かない手法があります / some methods fail in the bundled engine: $(tail -1 "$OUT.selftest")"
    rm -f "$OUT.selftest"
  fi
fi

say "完了 / done: $(du -sh "$OUT" | cut -f1)"
