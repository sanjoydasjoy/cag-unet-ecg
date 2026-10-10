"""Build the frozen PTB-XL split manifests once (WORK_PLAN 1.2).

Usage (from ecg_thesis/):
    python scripts/data/build_split_manifests.py

Writes data/splits/<split>.csv and data/splits/MANIFEST_INFO.json. Refuses to run
again once manifests exist; regeneration needs approval logged in RESEARCH_LOCK.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import add_manifest, write_split_manifests  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="Regenerate frozen manifests (needs lock approval).")
    ap.add_argument("--add", type=str, default=None, help="Add one new manifest (e.g. realnoise_dev) to the frozen set.")
    args = ap.parse_args()

    _, paths = load_config()
    metadata = load_ptbxl_metadata(paths.ptbxl_database_csv)
    if args.add:
        print(json.dumps({args.add: add_manifest(metadata, paths.splits_dir, args.add)}, indent=2))
        return
    info = write_split_manifests(metadata, paths.splits_dir, overwrite=bool(args.overwrite))
    print(json.dumps(info, indent=2))
    print(f"written_to={paths.splits_dir}")


if __name__ == "__main__":
    main()
