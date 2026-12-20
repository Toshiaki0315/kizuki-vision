.PHONY: dev app dmg test test-py test-ts test-rs lint setup-py samples screws compare check-licenses

APP_BUNDLE := src-tauri/target/release/bundle/macos/Kizuki-Vision.app
DMG_DIR := src-tauri/target/release/bundle/dmg

# Install npm dependencies (incl. the Tauri CLI) when package.json changes.
node_modules: package.json
	npm install
	@touch node_modules

# Run the desktop app with hot reload (Vite dev server + Tauri window).
dev: node_modules
	npm run tauri dev

# Build the release .app. Tauri ad-hoc signs the whole bundle
# (bundle.macOS.signingIdentity = "-" in src-tauri/tauri.conf.json).
app: node_modules
	npm run tauri build -- --bundles app
	codesign --verify --deep --strict $(APP_BUNDLE)
	@echo "Built (ad-hoc signed): $(APP_BUNDLE)"

# Build the release .dmg installer; the .app inside is ad-hoc signed the same way.
dmg: node_modules
	npm run tauri build -- --bundles dmg
	@echo "Built (ad-hoc signed app inside): $$(ls $(DMG_DIR)/*.dmg)"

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

test-rs:
	cd src-tauri && cargo test

test: test-py test-ts test-rs

lint:
	npm run typecheck
	cd src-tauri && cargo clippy --all-targets

check-licenses:
	@echo "Verify Python/Rust/Node licenses before pushing to GitHub."
