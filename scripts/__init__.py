from __future__ import annotations

import sys
from pathlib import Path

# Allow running scripts with `python -m scripts.<name>` without installation.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
