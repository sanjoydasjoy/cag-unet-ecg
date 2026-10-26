"""Zip everything Kaggle needs EXCEPT PTB-XL into one upload (a Kaggle "dataset").

Included: src/, scripts/, configs/, tests/, docs/, requirements.txt, README.md,
          data/noise_pools/ (NSTDB pools), data/splits/ (frozen manifests).
Excluded: data/raw, outputs, checkpoints, caches, git folders, any *.pt.

PTB-XL is added on Kaggle as its own dataset and located via THESIS_PTBXL_ROOT.

Usage (from ecg_thesis/):
    python scripts/setup/build_kaggle_bundle.py --out ../ecg_thesis_kaggle_bundle.zip
Then on kaggle.com: Datasets -> New Dataset -> upload the zip (name it e.g. "ecg-thesis-code").
Re-run and upload a new dataset version whenever the code changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCLUDE_DIRS = ("src", "scripts", "configs", "tests", "docs", "notebooks", "data/noise_pools", "data/splits", "data/calibration")
INCLUDE_FILES = ("requirements.txt", "README.md")
EXCLUDE_PARTS = {"__pycache__", ".git", ".pytest_cache", "_archive_pre_lock", "_superseded", "outputs", "checkpoints"}
EXCLUDE_SUFFIXES = {".pt", ".pth", ".ckpt", ".pyc", ".log"}


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for rel in INCLUDE_DIRS:
        base = PROJECT_ROOT / rel
        if not base.exists():
            raise FileNotFoundError(f"Required folder missing: {base}")
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            parts = set(path.relative_to(PROJECT_ROOT).parts)
            if parts & EXCLUDE_PARTS or path.suffix in EXCLUDE_SUFFIXES:
                continue
            files.append(path)
    for rel in INCLUDE_FILES:
        path = PROJECT_ROOT / rel
        if path.exists():
            files.append(path)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=str, default=str(PROJECT_ROOT.parent / "ecg_thesis_kaggle_bundle.zip"))
    args = ap.parse_args()

    required = [
        "data/splits/MANIFEST_INFO.json",
        "data/calibration/severity_additive_train.json",
        "data/calibration/severity_wide_train.json",
        "data/noise_pools/nstdb/fs500/bw",
        "data/noise_pools/nstdb/fs500/ma",
        "data/noise_pools/nstdb/fs500/em",
    ]
    for rel in required:
        if not (PROJECT_ROOT / rel).exists():
            raise FileNotFoundError(f"Missing required bundle content: {rel}")

    files = _iter_files()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            arc = Path("ecg_thesis") / path.relative_to(PROJECT_ROOT)
            zf.write(path, arc.as_posix())
            digest.update(arc.as_posix().encode())
            digest.update(path.read_bytes())
    info = {
        "bundle": str(out.resolve()),
        "n_files": len(files),
        "size_mb": round(out.stat().st_size / 1e6, 2),
        "content_sha256": digest.hexdigest(),
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
