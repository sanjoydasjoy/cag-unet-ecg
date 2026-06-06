"""Subprocess environment helpers for script runners."""

from __future__ import annotations

import os

from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"


def pythonpath_env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    src = str(_SRC_DIR)
    env["PYTHONPATH"] = src if not prev else f"{src}{os.pathsep}{prev}"
    return env
