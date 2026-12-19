.PHONY: dev app dmg test test-py test-ts test-rs lint setup-py samples compare check-licenses

dev:
	npm run tauri dev

app:
	npm run tauri build -- --bundles app
	codesign --force --deep --sign - src-tauri/target/release/bundle/macos/Kizuki-Vision.app

dmg:
	npm run tauri build -- --bundles dmg

setup-py:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r methods/requirements.txt

test-py:
	.venv/bin/python -m pytest tests/ --cov=methods --cov=tools --cov-report=term-missing

samples:
	.venv/bin/python -m tools.make_samples --out samples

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
