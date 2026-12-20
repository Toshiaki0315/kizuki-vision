.PHONY: dev app dmg engine-bundle test test-py test-ts coverage-ts test-rs coverage-rs lint setup-py samples screws compare check-licenses

APP_BUNDLE := src-tauri/target/release/bundle/macos/Kizuki-Vision.app
DMG_DIR := src-tauri/target/release/bundle/dmg

# Install npm dependencies (incl. the Tauri CLI) when package.json changes.
node_modules: package.json
	npm install
	@touch node_modules

# Run the desktop app with hot reload (Vite dev server + Tauri window).
dev: node_modules
	npm run tauri dev

# Build the release .app with the analysis engine inside (its own Python, the
# packages of .venv, the samples and the CNN weights: scripts/bundle_engine.sh),
# so it runs on a Mac without this repository. Ad-hoc signed
# (bundle.macOS.signingIdentity = "-"; scripts/package_app.sh signs it again).
# Needs .venv (make setup-py) and uv, which fetches a relocatable Python once.
app: node_modules
	npm run tauri build -- --bundles app
	bash scripts/package_app.sh
	@echo "Built (ad-hoc signed): $(APP_BUNDLE)"

# The .dmg installer of that .app.
dmg: node_modules
	npm run tauri build -- --bundles app
	bash scripts/package_app.sh --dmg

# Only the engine bundle the app carries (src-tauri/target/engine-bundle).
engine-bundle:
	bash scripts/bundle_engine.sh

# Python >= 3.10 venv in .venv with methods/requirements.txt (the app asks for this too).
setup-py:
	bash scripts/setup_python.sh

test-py:
	.venv/bin/python -m pytest tests/ --cov=methods --cov=tools --cov-report=term-missing

samples:
	.venv/bin/python -m tools.make_samples --out samples

# 300-image screw dataset (320x240, ~40 MB, git-ignored).
screws:
	.venv/bin/python -m tools.make_screws --out samples

compare:
	@for d in samples/*/; do echo "## $$d"; .venv/bin/python -m methods.compare --train-dir $$d/train --test-dir $$d/test --format table; done

test-ts:
	npm test

# TS coverage; fails below 90% (thresholds in vite.config.ts). HTML report in coverage/.
coverage-ts:
	npm run coverage

test-rs:
	cd src-tauri && cargo test

# Rust coverage (cargo install cargo-llvm-cov); fails below 90% of lines or regions, as in CI.
coverage-rs:
	cd src-tauri && cargo llvm-cov --ignore-filename-regex 'main\.rs' --fail-under-lines 90 --fail-under-regions 90

test: test-py test-ts test-rs

lint:
	npm run typecheck
	cd src-tauri && cargo clippy --all-targets

check-licenses:
	@echo "Verify Python/Rust/Node licenses before pushing to GitHub."
