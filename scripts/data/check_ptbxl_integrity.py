from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cagunet.config import load_config  # noqa: E402


def main() -> int:
    _, paths = load_config()

    print("PTB-XL integrity check")
    print("Root:", paths.ptbxl_root)

    required = [
        paths.ptbxl_database_csv,
        paths.ptbxl_scp_csv,
        paths.ptbxl_records_file,
        paths.ptbxl_sha256sums_file,
    ]

    missing_required = [p for p in required if not p.exists()]
    if missing_required:
        print("[FAIL] Missing required files:")
        for p in missing_required:
            print(" -", p)
        return 2

    # Check SHA256SUMS references exist
    missing_manifest_paths: list[str] = []
    for line in paths.ptbxl_sha256sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        rel = parts[1]
        if not (paths.ptbxl_root / rel).exists():
            missing_manifest_paths.append(rel)

    if missing_manifest_paths:
        print(f"[FAIL] Missing {len(missing_manifest_paths)} files referenced in SHA256SUMS.txt")
        for rel in missing_manifest_paths[:50]:
            print(" -", rel)
        if len(missing_manifest_paths) > 50:
            print(" ...")
        return 3

    print("[OK] All files referenced by SHA256SUMS.txt exist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
