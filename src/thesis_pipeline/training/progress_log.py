"""Line-buffered progress lines for terminals and Kaggle notebooks."""
from __future__ import annotations

import sys


def log_live(msg: str) -> None:
    """Print immediately; stderr streams live in many notebook shells."""
    print(msg, file=sys.stderr, flush=True)
