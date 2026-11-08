"""Compare digitized signals with what the device printed: heart rate from the signal against the printed rate.

  python scripts/check_printed.py --out data/check_printed.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
FS = 500


def heart_rate(x: np.ndarray) -> float:
    """Median beat rate of one signal from the peaks of its slope energy; NaN when too little of it exists."""
    good = np.isfinite(x)
    if good.sum() < 2000:
        return float("nan")
    x = np.interp(np.arange(len(x)), np.nonzero(good)[0], x[good])
    x = x[int(0.2 * FS) : -int(0.2 * FS)]  # the jump after the calibration pulse must not set the threshold
    energy = np.convolve(np.diff(x) ** 2, np.ones(40) / 40, mode="same")
    candidates, _ = find_peaks(energy, distance=int(0.25 * FS))
    if len(candidates) < 3:
        return float("nan")
    strong = np.sort(energy[candidates])[::-1]
    # relative to a typical beat and not to the largest artefact: the median of the stronger half of the candidates
    peaks = candidates[energy[candidates] >= 0.3 * np.median(strong[: max(3, len(strong) // 2)])]
    if len(peaks) < 3:
        return float("nan")
    return float(60.0 * FS / np.median(np.diff(peaks)))


def best_signal(path: Path) -> tuple[np.ndarray | None, str]:
    z = np.load(path, allow_pickle=False)
    if z["rhythm"].size:
        return z["rhythm"], "rhythm"
    s = z["signals"]
    cover = np.isfinite(s).mean(axis=0)
    # V6 to V4 are the rows least disturbed by neighbours on a 12x1 sheet
    for j in (11, 10, 9):
        if cover[j] > 0.8:
            return s[:, j], str(z["leads"][j])
    return None, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "data/metadata.csv")
    ids = pd.read_csv(ROOT / "private/id_map.csv")
    rep = pd.read_csv(ROOT / "data/digitize_report.csv")
    rows = []
    for m in meta.itertuples():
        src = ids[ids["id"] == m.id].iloc[0]
        stem = Path(src["original_file"]).stem
        old = ROOT / "data/signals" / f"old_{stem}.npz"
        path = old if src["batch"] == "old" and old.exists() else ROOT / "data/signals" / f"{stem}.npz"
        sig, used = best_signal(path)
        rows.append({"id": m.id, "layout": m.layout, "printed_hr": m.heart_rate, "digitized_hr": heart_rate(sig) if sig is not None else np.nan, "signal": used})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    both = df.dropna(subset=["printed_hr", "digitized_hr"])
    for name, g in both.groupby("layout"):
        err = (g["digitized_hr"] - g["printed_hr"]).abs()
        print(name, "n", len(g), "median abs error %.1f bpm" % err.median(), "within 5 bpm %.2f" % (err <= 5).mean(), "within 10 bpm %.2f" % (err <= 10).mean(),
              "corr %.3f" % np.corrcoef(g["digitized_hr"], g["printed_hr"])[0, 1])


if __name__ == "__main__":
    main()
