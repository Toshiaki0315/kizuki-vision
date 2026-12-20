#!/usr/bin/env bash
# Put the self-contained engine (scripts/bundle_engine.sh) into the .app that
# `tauri build --bundles app` made, sign it ad hoc again and, with --dmg, make
# the installer disk image. Run by `make app` and `make dmg`.
#
#   bash scripts/package_app.sh [--dmg]
#
# KIZUKI_APP overrides the .app; KIZUKI_SKIP_ENGINE_BUILD=1 reuses an engine
# bundle made before (src-tauri/target/engine-bundle, or KIZUKI_BUNDLE_OUT).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="${KIZUKI_APP:-$ROOT/src-tauri/target/release/bundle/macos/Kizuki-Vision.app}"
BUNDLE="${KIZUKI_BUNDLE_OUT:-$ROOT/src-tauri/target/engine-bundle}"
DMG_DIR="$ROOT/src-tauri/target/release/bundle/dmg"
MAKE_DMG=0
[ "${1:-}" = "--dmg" ] && MAKE_DMG=1

say() { printf '==> %s\n' "$*"; }
fail() {
  printf '[エラー / Error] %s\n' "$*" >&2
  exit 1
}

[ -d "$APP" ] || fail "アプリがありません / no app: $APP (npm run tauri build -- --bundles app)"
if [ -z "${KIZUKI_SKIP_ENGINE_BUILD:-}" ]; then
  KIZUKI_BUNDLE_OUT="$BUNDLE" bash "$ROOT/scripts/bundle_engine.sh"
fi
[ -x "$BUNDLE/python/bin/python3" ] || fail "エンジンの同梱物がありません / no engine bundle: $BUNDLE"

TARGET="$APP/Contents/Resources/engine"
say "アプリに入れる / into the app: $TARGET"
rm -rf "$TARGET"
mkdir -p "$APP/Contents/Resources"
cp -R "$BUNDLE" "$TARGET"

# Every executable and library inside must carry its own signature before the
# app is sealed (Apple Silicon refuses to run unsigned code).
say "署名 (アドホック) / signing (ad hoc)"
SIGN_LOG="$(mktemp)"
find "$TARGET" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0 |
  while IFS= read -r -d '' f; do
    if file -b "$f" | grep -q 'Mach-O'; then printf '%s\0' "$f"; fi
  done |
  xargs -0 -n 200 codesign --force --sign - --timestamp=none 2>"$SIGN_LOG" ||
  fail "署名に失敗しました / signing failed: $(grep -v 'replacing existing signature' "$SIGN_LOG")"
echo "    $(grep -c 'replacing existing signature' "$SIGN_LOG") files"
# Re-seal the app, keeping what Tauri set (Hardened Runtime, entitlements).
codesign --force --sign - --timestamp=none --preserve-metadata=entitlements,requirements,flags,runtime "$APP" 2>/dev/null
codesign --verify --deep --strict "$APP"
rm -f "$SIGN_LOG"
say "アプリ / app: $APP ($(du -sh "$APP" | cut -f1))"

if [ "$MAKE_DMG" = 1 ]; then
  VERSION="$(sed -n 's/^ *"version": *"\([^"]*\)".*/\1/p' "$ROOT/src-tauri/tauri.conf.json" | head -1)"
  DMG="$DMG_DIR/Kizuki-Vision_${VERSION}_aarch64.dmg"
  STAGE="$(mktemp -d)"
  trap 'rm -rf "$STAGE" "$SIGN_LOG"' EXIT
  cp -R "$APP" "$STAGE/"
  ln -s /Applications "$STAGE/Applications"
  mkdir -p "$DMG_DIR"
  rm -f "$DMG"
  say "ディスクイメージ / disk image"
  hdiutil create -quiet -volname "Kizuki-Vision" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
  say "完了 / done: $DMG ($(du -sh "$DMG" | cut -f1))"
fi
