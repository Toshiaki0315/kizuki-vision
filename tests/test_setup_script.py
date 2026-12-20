"""Tests for scripts/setup_python.sh, run on a copy of the script with a fake Python
(no network, the real .venv is never touched)."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup_python.sh"

FAKE_PYTHON = """#!/bin/sh
# Fake interpreter: reports version $FAKE_VERSION, logs every call, fakes venv / pip / check_env.
echo "$0 $*" >> "$FAKE_LOG"
case "$*" in
  *sys.version_info*) echo "$FAKE_VERSION" ;;
  --version) echo "Python $FAKE_VERSION" ;;
  "-m venv "*)
    mkdir -p "$3/bin" && cp "$0" "$3/bin/python" ;;
  "-m methods.check_env") echo '{"ok": '"$FAKE_CHECK_OK"'}'; [ "$FAKE_CHECK_OK" = true ]; exit $? ;;
esac
exit 0
"""


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "methods").mkdir()
    shutil.copy(SCRIPT, root / "scripts" / "setup_python.sh")
    (root / "methods" / "requirements.txt").write_text("numpy>=1.26.0\n")
    fake = tmp_path / "bin" / "python3.12"
    fake.parent.mkdir()
    fake.write_text(FAKE_PYTHON)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return root, fake, tmp_path / "calls.log"


def run(root: Path, fake: Path, log: Path, version="3 12", check_ok=True):
    env = {
        **os.environ,
        "KIZUKI_SETUP_PYTHON": str(fake),
        "FAKE_VERSION": version,
        "FAKE_LOG": str(log),
        "FAKE_CHECK_OK": "true" if check_ok else "false",
    }
    # Run from another folder: the script must find the repository by itself.
    return subprocess.run(["bash", str(root / "scripts" / "setup_python.sh")], cwd="/", env=env,
                          capture_output=True, text=True)


def test_creates_venv_installs_requirements_and_checks(repo):
    root, fake, log = repo
    out = run(root, fake, log)
    assert out.returncode == 0, out.stderr
    calls = log.read_text()
    venv_python = str(root / ".venv" / "bin" / "python")
    assert f"{fake} -m venv {root / '.venv'}" in calls
    assert f"{venv_python} -m pip install -r {root / 'methods' / 'requirements.txt'}" in calls
    assert f"{venv_python} -m tools.fetch_weights" in calls
    assert calls.index("tools.fetch_weights") < calls.index("methods.check_env")
    assert f"{venv_python} -m methods.check_env" in calls
    assert "完了しました" in out.stdout


def test_reuses_a_working_venv(repo):
    root, fake, log = repo
    assert run(root, fake, log).returncode == 0
    log.write_text("")
    assert run(root, fake, log).returncode == 0
    assert "-m venv" not in log.read_text()


def test_rejects_python_older_than_3_10_with_install_hints(repo):
    root, fake, log = repo
    out = run(root, fake, log, version="3 9")
    assert out.returncode == 1
    assert "brew install python@3.13" in out.stderr
    assert not (root / ".venv").exists()


def test_rebuilds_a_venv_whose_python_is_gone(repo):
    root, fake, log = repo
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "stale.txt").write_text("x")
    out = run(root, fake, log)
    assert out.returncode == 0, out.stderr
    assert not (root / ".venv" / "stale.txt").exists()
    assert (root / ".venv" / "bin" / "python").exists()


def test_fails_when_the_check_still_finds_missing_packages(repo):
    root, fake, log = repo
    out = run(root, fake, log, check_ok=False)
    assert out.returncode == 1
    assert "Some packages are still missing" in out.stderr


def test_makefile_setup_uses_the_script():
    makefile = (ROOT / "Makefile").read_text()
    target = makefile.split("\nsetup-py:")[1].split("\n\n")[0]
    assert "scripts/setup_python.sh" in target
