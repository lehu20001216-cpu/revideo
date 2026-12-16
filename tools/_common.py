"""Shared path constants, dynamic script module loader, and subprocess helpers for tools/."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

TOOLS_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = TOOLS_ROOT.parent
SCRIPTS_ROOT: Path = REPO_ROOT / "scripts"
TESTS_ROOT: Path = REPO_ROOT / "tests"
PYTHON: str = sys.executable


def load_script_module(name: str) -> Any:
    """Dynamically load a script module by relative stem under ``scripts/`` (e.g. ``'check'`` or ``'fx/motion_blur'``)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_ROOT / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"Failed to locate script module: {name}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_tool_command(args: Sequence[Any], *, timeout: int = 90) -> subprocess.CompletedProcess:
    """Run a command with UTF-8 captured output and bounded timeout."""
    return subprocess.run(
        [str(a) for a in args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
