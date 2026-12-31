"""Tests for scripts/bundle_engine.sh, run on a copy of the script with a fake
relocatable Python (no uv, no network; the real .venv is never touched)."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bundle_engine.sh"

FAKE_PYTHON = """#!/bin/sh
# Fake relocatable interpreter: version $FAKE_VERSION, site-packages next to itself.
# Settings come from a file: the script checks the engine with a clean environment.
home="$(cd "$(dirname "$0")/.." && pwd)"
. "$FAKE_SETTINGS"
echo "$*" >> "$FAKE_LOG"
case "$*" in
  *sys.version_info*) echo "$FAKE_VERSION" ;;
  *sysconfig*) echo "$home/lib/python$FAKE_VERSION/site-packages" ;;
  "-m compileall"*) exit 0 ;;
  "-m methods.check_env") echo '{"ok": '"$FAKE_CHECK_OK"'}'; [ "$FAKE_CHECK_OK" = true ]; exit $? ;;
  "-m methods.gui_server") cat > /dev/null; echo '{"id": 1, "ok": true, "result": {}}' ;;
  "-m methods.self_test"*) echo '{"ok": '"$FAKE_SELFTEST_OK"'}'; [ "$FAKE_SELFTEST_OK" = true ]; exit $? ;;
esac
exit 0
"""


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "methods").mkdir()
    shutil.copy(SCRIPT, repo / "scripts" / "bundle_engine.sh")
    (repo / "methods" / "gui_server.py").write_text("# engine\n")
    (repo / "methods" / "base.py").write_text("# base\n")

    pyhome = tmp_path / "cpython"
    (pyhome / "bin").mkdir(parents=True)
    fake = pyhome / "bin" / "python3.13"
    settings = tmp_path / "fake.sh"
    fake.write_text(FAKE_PYTHON.replace("$FAKE_SETTINGS", str(settings)))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    (pyhome / "bin" / "python3").symlink_to("python3.13")
    for junk in ("include/python3.13", "share/man", "lib/python3.13/test", "lib/python3.13/tkinter"):
        (pyhome / junk).mkdir(parents=True)
    (pyhome / "lib/python3.13/os.py").write_text("# stdlib\n")

    site = tmp_path / "venv/lib/python3.13/site-packages"
    for pkg in ("numpy", "torch/include", "torch/nn", "pytest", "_pytest", "pip", "numpy/__pycache__",
                "networkx", "pygments", "setuptools", "scipy/tests", "scipy/linalg/tests", "scipy/linalg"):
        (site / pkg).mkdir(parents=True, exist_ok=True)
    (site / "numpy/__init__.py").write_text("")
    (site / "numpy/__pycache__/x.pyc").write_text("")
    (site / "a1_coverage.pth").write_text("import coverage\n")
    (site / "coverage").mkdir()
    weights = tmp_path / "resnet18-f37072fd.pth"
    weights.write_text("weights")

    out = tmp_path / "out"
    env = {
        **os.environ,
        "KIZUKI_BUNDLE_OUT": str(out),
        "KIZUKI_BUNDLE_PYTHON_HOME": str(pyhome),
        "KIZUKI_BUNDLE_SITE": str(site),
        "KIZUKI_BUNDLE_WEIGHTS": str(weights),
        "FAKE_VERSION": "3.13",
        "FAKE_CHECK_OK": "true",
        "FAKE_SELFTEST_OK": "true",
        "FAKE_LOG": str(tmp_path / "log"),
    }
    return repo, out, env


def run(repo: Path, env: dict) -> subprocess.CompletedProcess:
    settings = Path(env["FAKE_LOG"]).parent / "fake.sh"
    settings.write_text("".join(f"{k}='{env[k]}'\n" for k in ("FAKE_VERSION", "FAKE_CHECK_OK", "FAKE_SELFTEST_OK", "FAKE_LOG")))
    return subprocess.run(
        ["bash", str(repo / "scripts" / "bundle_engine.sh")], env=env, capture_output=True, text=True, timeout=60
    )


def test_builds_a_self_contained_engine(setup):
    repo, out, env = setup
    r = run(repo, env)
    assert r.returncode == 0, r.stderr
    assert (out / "python/bin/python3").is_symlink()  # the install's links kept
    site = out / "python/lib/python3.13/site-packages"
    assert (site / "numpy/__init__.py").exists() and (site / "torch/nn").is_dir()
    # Test tools, caches and build-only files stay out.
    for gone in ("pytest", "_pytest", "pip", "coverage", "a1_coverage.pth", "torch/include", "numpy/__pycache__",
                 "networkx", "pygments", "setuptools", "scipy/tests", "scipy/linalg/tests"):
        assert not (site / gone).exists(), gone
    assert (site / "scipy/linalg").is_dir()
    for gone in ("include", "share", "lib/python3.13/test", "lib/python3.13/tkinter"):
        assert not (out / "python" / gone).exists(), gone
    assert (out / "python/lib/python3.13/os.py").exists()
    assert sorted(p.name for p in (out / "methods").iterdir()) == ["base.py", "gui_server.py"]
    assert (out / "torch/hub/checkpoints/resnet18-f37072fd.pth").read_text() == "weights"
    assert (out / "samples").is_dir()
    log = Path(env["FAKE_LOG"]).read_text()
    assert "-m compileall" in log and "-m methods.check_env" in log and "-m methods.gui_server" in log


def test_refuses_a_python_of_another_version(setup):
    repo, out, env = setup
    r = run(repo, {**env, "FAKE_VERSION": "3.12"})
    assert r.returncode != 0
    assert "3.12" in r.stderr and "3.13" in r.stderr


def test_fails_when_the_bundled_engine_does_not_check_out(setup):
    repo, out, env = setup
    r = run(repo, {**env, "FAKE_CHECK_OK": "false"})
    assert r.returncode != 0
    assert "確認に失敗" in r.stderr


def test_needs_the_weights(setup, tmp_path):
    repo, out, env = setup
    r = run(repo, {**env, "KIZUKI_BUNDLE_WEIGHTS": str(tmp_path / "none.pth")})
    assert r.returncode != 0
    assert "make setup-py" in r.stderr
    assert not out.exists()  # nothing half-built


def test_skipping_the_check(setup):
    repo, out, env = setup
    r = run(repo, {**env, "FAKE_CHECK_OK": "false", "KIZUKI_BUNDLE_SKIP_CHECK": "1"})
    assert r.returncode == 0, r.stderr
    assert "methods.check_env" not in Path(env["FAKE_LOG"]).read_text()


def test_runs_every_method_on_the_committed_sample(setup):
    repo, out, env = setup
    sample = repo / "samples/基板配線/test"
    sample.mkdir(parents=True)
    (sample / "ok_0.png").write_text("png")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "samples"], cwd=repo, check=True)
    r = run(repo, env)
    assert r.returncode == 0, r.stderr
    assert (out / "samples/基板配線/test/ok_0.png").exists()
    assert "-m methods.self_test samples/基板配線" in Path(env["FAKE_LOG"]).read_text()

    r = run(repo, {**env, "FAKE_SELFTEST_OK": "false"})
    assert r.returncode != 0
    assert "動かない手法" in r.stderr



def test_compiled_files_stay_valid_after_the_app_copies_them(setup):
    # package_app.sh copies the engine, which changes the .py times: .pyc files checked
    # against those times would be ignored, and every start would compile again.
    repo, out, env = setup
    assert run(repo, env).returncode == 0
    compiled = [line for line in Path(env["FAKE_LOG"]).read_text().splitlines() if "compileall" in line]
    assert compiled and all("--invalidation-mode unchecked-hash" in line for line in compiled)


def test_app_asks_for_the_macos_its_packages_need():
    """The app must not install on a macOS older than the bundled PyTorch runs on."""
    import json
    import re
    from importlib.metadata import distribution

    conf = json.loads((ROOT / "src-tauri" / "tauri.conf.json").read_text())
    minimum = tuple(int(v) for v in conf["bundle"]["macOS"]["minimumSystemVersion"].split("."))
    tags = re.findall(r"macosx_(\d+)_(\d+)", distribution("torch").read_text("WHEEL") or "")
    if not tags:
        pytest.skip("torch here is not a macOS build")
    assert minimum >= max((int(a), int(b)) for a, b in tags)


def test_app_declares_its_languages():
    """macOS shows its own panels (choosing a folder) in English unless the app says it speaks more."""
    import plistlib

    info = plistlib.loads((ROOT / "src-tauri" / "Info.plist").read_bytes())
    assert sorted(info["CFBundleLocalizations"]) == sorted(p.stem for p in (ROOT / "src" / "i18n").glob("*.json"))


def test_copies_the_python_behind_a_link(setup, tmp_path):
    # uv names a minor version (cpython-3.13-...) by a link to the real install. Copying the
    # link would put this Mac's path into the app and strip uv's own Python.
    repo, out, env = setup
    real = Path(env["KIZUKI_BUNDLE_PYTHON_HOME"])
    before = sorted(p.relative_to(real) for p in real.rglob("*"))
    link = tmp_path / "cpython-3.13"
    link.symlink_to(real)
    r = run(repo, {**env, "KIZUKI_BUNDLE_PYTHON_HOME": str(link)})
    assert r.returncode == 0, r.stderr
    assert not (out / "python").is_symlink() and (out / "python/lib/python3.13/os.py").exists()
    assert sorted(p.relative_to(real) for p in real.rglob("*")) == before
