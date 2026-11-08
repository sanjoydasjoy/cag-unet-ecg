"""Digitize flattened sheets to 12-lead signals. Saves one .npz per sheet (signals only, nothing identifying) and one report row.

  python scripts/digitize_sheets.py --dir "../../ECG CROPPED" --out data/signals --report data/digitize_report.csv [--limit 5] [--files a b]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ecgdig.imageio import read_rgb  # noqa: E402
from ecgdig.layout import read_layout  # noqa: E402
from ecgdig.trace import FS, LEADS, digitize  # noqa: E402

COLUMNS = ["file", "layout", "layout_unsure", "n_pulses", "n_rows", "px_mm_x", "px_mm_y", "grid_ok", "coverage", "rhythm_lead", "rhythm_corr", "rhythm_rmse_mv", "rhythm_lag_ms",
           "einthoven_corr", "einthoven_rmse_mv", "aug_sum_rmse_mv", "peak_mv", "flags"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--files", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.dir).glob("*.jpg"))
    if args.files:
        files = [f for f in files if f.stem in set(args.files)]
    if args.limit:
        files = files[: args.limit]
    t0 = time.perf_counter()
    with open(args.report, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        for i, f in enumerate(files, 1):
            rgb = read_rgb(f)
            L = read_layout(rgb, ocr=False)
            D = digitize(rgb, L)
            np.savez_compressed(out / f"{f.stem}.npz", signals=D.signals.astype(np.float32), rhythm=np.array([]) if D.rhythm is None else D.rhythm.astype(np.float32),
                                leads=np.array(LEADS), fs=FS, layout=L.layout)
            c = D.checks
            wr.writerow({"file": f.stem, "layout": L.layout, "layout_unsure": int(L.layout_unsure), "n_pulses": len(L.pulses), "n_rows": len(D.baselines),
                         "px_mm_x": round(L.px_per_mm_x, 2), "px_mm_y": round(L.px_per_mm_y, 2), "grid_ok": int(L.grid_ok), "coverage": round(float(np.isfinite(D.signals).mean()), 3),
                         "rhythm_lead": c.get("rhythm_lead", ""), "rhythm_corr": round(c.get("rhythm_vs_lead_corr", float("nan")), 3), "rhythm_rmse_mv": round(c.get("rhythm_vs_lead_rmse_mv", float("nan")), 4),
                         "rhythm_lag_ms": c.get("rhythm_lag_ms", ""), "einthoven_corr": round(c.get("einthoven_corr", float("nan")), 3),
                         "einthoven_rmse_mv": round(c.get("einthoven_rmse_mv", float("nan")), 4), "aug_sum_rmse_mv": round(c.get("augmented_sum_rmse_mv", float("nan")), 4),
                         "peak_mv": round(float(np.nanmax(np.abs(D.signals))) if np.isfinite(D.signals).any() else float("nan"), 2), "flags": ";".join(D.flags)})
            fh.flush()
            if i % 25 == 0:
                print(f"{i}/{len(files)} | {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"done {len(files)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
