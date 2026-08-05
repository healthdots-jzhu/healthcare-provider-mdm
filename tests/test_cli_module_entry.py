from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_module_entrypoint_runs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "provider_registry", "--help"],
        cwd=repo_root,
        env={**dict(__import__("os").environ), "PYTHONPATH": str(repo_root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert "usage:" in result.stdout.lower() or "usage:" in result.stderr.lower()


def test_status_subcommand_runs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "provider_registry", "status"],
        cwd=repo_root,
        env={**dict(__import__("os").environ), "PYTHONPATH": str(repo_root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert "provider-registry" in result.stdout.lower()
    assert "environment" in result.stdout.lower()
