"""Shared paths for runnable scripts."""

from __future__ import annotations

from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

PIPELINE_DIR = SCRIPTS_DIR / "pipeline"
EXPERIMENTS_DIR = SCRIPTS_DIR / "experiments"
DIAGNOSTICS_DIR = SCRIPTS_DIR / "diagnostics"

TRAIN_SCRIPT = PIPELINE_DIR / "train_stage2_to_stage7.py"
EVAL_SCRIPT = PIPELINE_DIR / "eval_stage2_to_stage7.py"
REPLAY_SCRIPT = PIPELINE_DIR / "replay_stage2_to_stage7.py"
