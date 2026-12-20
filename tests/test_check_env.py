"""TDD tests for the dependency check the GUI runs before starting the engine (methods/check_env.py).

check_env must work with the standard library alone, because it runs exactly
when the packages may be missing.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from methods import check_env

ROOT = Path(__file__).resolve().parents[1]


def test_reports_ok_in_this_environment(monkeypatch, tmp_path):
    weights = tmp_path / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    status = check_env.check()
    assert status["ok"] is True
    assert status["missing"] == []
    assert status["python"] == ".".join(map(str, sys.version_info[:3]))


def test_lists_missing_packages(monkeypatch):
    monkeypatch.setattr(check_env, "weights_path", lambda: __import__("pathlib").Path(__file__))
    real = check_env.find_spec
    monkeypatch.setattr(check_env, "find_spec", lambda name: None if name in ("sklearn", "PIL") else real(name))
    status = check_env.check()
    assert status["ok"] is False
    assert status["missing"] == ["scikit-learn", "pillow"]


def test_rejects_an_old_python(monkeypatch):
    monkeypatch.setattr(check_env, "python_version", lambda: (3, 9, 6))
    status = check_env.check()
    assert status["ok"] is False
    assert status["python_too_old"] is True
    assert status["python"] == "3.9.6"
    assert status["min_python"] == "3.10"


def test_required_packages_match_requirements_txt():
    reqs = (ROOT / "methods" / "requirements.txt").read_text().splitlines()
    names = {line.split(">=")[0].split("==")[0].strip().lower() for line in reqs if line.strip() and not line.startswith("#")}
    runtime = names - {"pytest", "pytest-cov"}
    assert {pkg for pkg, _ in check_env.REQUIRED} == runtime


def test_reports_missing_cnn_weights(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    status = check_env.check()
    assert status["ok"] is False
    assert status["missing"] == ["resnet18-weights"]
    (tmp_path / "hub" / "checkpoints").mkdir(parents=True)
    (tmp_path / "hub" / "checkpoints" / "resnet18-f37072fd.pth").write_bytes(b"x")
    assert check_env.check()["ok"] is True


def test_weights_location_matches_pytorch(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from methods import patchcore_cnn
    for env in ({"TORCH_HOME": str(tmp_path / "th")}, {"XDG_CACHE_HOME": str(tmp_path / "xdg")}, {}):
        for k in ("TORCH_HOME", "XDG_CACHE_HOME"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert check_env.weights_path() == patchcore_cnn.weights_path()


def test_uses_only_the_standard_library():
    tree = ast.parse((ROOT / "methods" / "check_env.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


@pytest.mark.parametrize("ok", [True, False])
def test_main_prints_json_and_sets_the_exit_code(monkeypatch, capsys, ok):
    monkeypatch.setattr(check_env, "check", lambda: {"ok": ok, "missing": [] if ok else ["numpy"]})
    assert check_env.main() == (0 if ok else 1)
    assert json.loads(capsys.readouterr().out)["ok"] is ok


def test_runs_as_a_module():
    out = subprocess.run([sys.executable, "-m", "methods.check_env"], cwd=ROOT, capture_output=True, text=True)
    status = json.loads(out.stdout)
    assert out.returncode == (0 if status["ok"] else 1)
    assert set(status["missing"]) <= {"resnet18-weights"}  # weights may not be downloaded yet
