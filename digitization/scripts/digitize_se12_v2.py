"""Re-digitize the EDAN SE-12 (12 x 1) sheets with the learned trace map (Open-ECG-Digitizer's segmentation network,
scripts/oed_signal_masks.py) in place of the classical mask, rows at 2 mm spacing, the six packed limb rows tracked jointly and the
six chest rows one by one (src/ecgdig/trace.py). Writes data/signals_se12_v2/*.npz and a report with the reference-free checks next
to those of the first version (data/digitize_report.csv), so the gain is measured on every sheet, not on the two used for tuning.

  python scripts/digitize_se12_v2.py [--cut 40]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHEETS = Path(os.environ.get("BDECG_SHEETS_DIR", ROOT / "private" / "sheets"))  # cropped sheet images (not distributed)
sys.path.insert(0, str(ROOT / "src"))

from ecgdig.imageio import read_rgb  # noqa: E402
from ecgdig.layout import read_layout  # noqa: E402
from ecgdig.trace import digitize  # noqa: E402

TUNED_ON = {"IMG_5078", "IMG_5050"}  # the two sheets looked at while designing the method


def fill_limb_leads(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill missing limb-lead samples from the others (only two limb leads are independent: III = II - I, aVR = -(I + II) / 2,
    aVL = I - II / 2, aVF = II - I / 2). I and II are first completed from any available pair, then the rest is derived where
    missing. Returns the filled signals and a mask of derived samples. The reference-free checks are computed BEFORE this."""
    s = s.copy()
    I, II, III, aVR, aVL, aVF = (s[:, k].copy() for k in range(6))
    derived = np.zeros(s.shape, bool)
    cand_I = [I, II - III, -2 * aVR - II, aVL + II / 2]
    cand_II = [II, I + III, -2 * aVR - I, aVF + I / 2]
    for k, cands in ((0, cand_I), (1, cand_II)):
        out = s[:, k].copy()
        for c in cands[1:]:
            m = ~np.isfinite(out) & np.isfinite(c)
            out[m] = c[m]
            derived[m, k] = True
        s[:, k] = out
    I, II = s[:, 0], s[:, 1]
    for k, val in ((2, II - I), (3, -(I + II) / 2), (4, I - II / 2), (5, II - I / 2)):
        m = ~np.isfinite(s[:, k]) & np.isfinite(val)
        s[m, k] = val[m]
        derived[m, k] = True
    return s, derived


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=int, default=40, help="probability (0-255) above which the map counts as trace")
    ap.add_argument("--out", default=str(ROOT / "data" / "signals_se12_v2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = [l.strip() for l in open(ROOT / "private" / "se12_files.txt", encoding="utf-8") if l.strip()]
    old = pd.read_csv(ROOT / "data" / "digitize_report.csv").set_index("file")
    rows = []
    for stem in files:
        mp = ROOT / "private" / "oed_masks" / f"{stem}.png"
        if not mp.exists():
            continue
        t0 = time.perf_counter()
        im = read_rgb(SHEETS / f"{stem}.jpg")
        lay = read_layout(im, ocr=False)
        if lay.layout != "12x1":
            lay.layout = "12x1"  # the four sheets the detector called 3x4+1 (visual review)
        mask = cv2.imread(str(mp), 0) > args.cut
        d = digitize(im, lay, mask)
        filled, derived = fill_limb_leads(d.signals)
        np.savez_compressed(out / f"{stem}.npz", signals=filled.astype(np.float32), derived=derived, traced=d.signals.astype(np.float32), leads=np.array(
            ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")), layout="12x1")
        o = old.loc[stem] if stem in old.index else None
        rows.append({"file": stem, "tuned_on": stem in TUNED_ON, "n_rows": len(d.baselines), "flags": ";".join(d.flags),
                     "coverage_traced": round(float(np.isfinite(d.signals).mean()), 3),
                     "coverage": round(float(np.isfinite(filled).mean()), 3),
                     "chest_coverage": round(float(np.isfinite(d.signals[:, 6:]).mean()), 3),
                     "derived_share": round(float(derived.mean()), 3),
                     "einthoven_corr": round(d.checks.get("einthoven_corr", np.nan), 3),
                     "einthoven_rmse_mv": round(d.checks.get("einthoven_rmse_mv", np.nan), 4),
                     "aug_sum_rmse_mv": round(d.checks.get("augmented_sum_rmse_mv", np.nan), 4),
                     "v1_einthoven_corr": None if o is None else o["einthoven_corr"],
                     "v1_coverage": None if o is None else o["coverage"], "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{stem} rows {len(d.baselines)} einthoven {rows[-1]['einthoven_corr']} (v1 {rows[-1]['v1_einthoven_corr']})", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "digitize_report_se12_v2.csv", index=False)
    ev = df[~df.tuned_on]
    usable = lambda c, e: (c >= 0.9) & (e >= 0.7)  # noqa: E731 - same rule as the external report
    print(f"sheets {len(df)} (excluding the 2 tuning sheets: {len(ev)})")
    print(f"Einthoven corr median: v2 {ev.einthoven_corr.median():.2f} | v1 {ev.v1_einthoven_corr.median():.2f}")
    print(f"usable: v2 {int(usable(ev.coverage, ev.einthoven_corr).sum())} | v1 {int(usable(ev.v1_coverage, ev.v1_einthoven_corr).sum())}")


if __name__ == "__main__":
    main()
