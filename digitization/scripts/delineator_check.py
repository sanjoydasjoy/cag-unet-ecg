"""How well does a single-lead delineator reproduce the device's global intervals on real 500 Hz recordings (no digitization)?

Clean PTB-XL records (no noise annotation), one lead at a time, against GE 12SL global values from PTB-XL+. This separates the
delineator's own error from the digitizer's. Methods compared:
  nk_dwt_raw    the thesis's lead_ii_intervals_ms (neurokit2 DWT on the raw lead)
  nk_dwt_clean  neurokit2 DWT on the neurokit-cleaned lead
  median_beat   median beat of the 10 s lead, onsets / offsets where the slope envelope crosses a fraction of its QRS peak
                (the device algorithms also measure on a median beat)

  python scripts/delineator_check.py --n 150 --leads II V1 V5
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
PTBXL = ROOT.parents[1] / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
SL12 = ROOT.parents[1] / "kaggle_results" / "kaggle_eval_test" / "ptb-xl-plus" / "features" / "12sl_features.csv"
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 500
T_END = "tangent"


def nk_dwt(x: np.ndarray, clean: bool) -> tuple[float, float, float]:
    import neurokit2 as nk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            c = nk.ecg_clean(x, sampling_rate=FS)
            _, info = nk.ecg_peaks(c, sampling_rate=FS)
            _, w = nk.ecg_delineate(c if clean else x, info["ECG_R_Peaks"], sampling_rate=FS, method="dwt")
        except Exception:  # noqa: BLE001
            return np.nan, np.nan, np.nan

    def dur(a: str, b: str) -> float:
        d = (np.asarray(w.get(a, []), float) - np.asarray(w.get(b, []), float)) / FS * 1000
        d = d[np.isfinite(d) & (d > 0)]
        return float(np.median(d)) if d.size else np.nan

    return dur("ECG_R_Offsets", "ECG_R_Onsets"), dur("ECG_T_Offsets", "ECG_R_Onsets"), dur("ECG_R_Onsets", "ECG_P_Onsets")


def median_beat_intervals(x: np.ndarray, frac_qrs: float = 0.12, frac_wave: float = 0.25) -> tuple[float, float, float]:
    """(QRS, QT, PR) ms from the median beat of one lead.

    Beats: neurokit R peaks. Median beat over -0.40 .. +0.60 s around R. A band-passed slope envelope (|derivative| smoothed
    over 20 ms) marks QRS onset / offset where it falls below ``frac_qrs`` of its QRS maximum, searching outwards from R.
    T end: tangent method on the steepest descending (or ascending, for negative T) limb after the T peak. P onset: the
    envelope of the 0.5-20 Hz signal before QRS onset falls below ``frac_wave`` of the P-wave slope maximum."""
    import neurokit2 as nk
    from scipy.signal import butter, filtfilt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            c = nk.ecg_clean(x, sampling_rate=FS)
            r = nk.ecg_peaks(c, sampling_rate=FS)[1]["ECG_R_Peaks"]
        except Exception:  # noqa: BLE001
            return np.nan, np.nan, np.nan
    b, a = butter(2, [0.5 / (FS / 2), 40 / (FS / 2)], "band")
    y = filtfilt(b, a, x)
    if len(r) < 3:
        return np.nan, np.nan, np.nan
    rr = float(np.median(np.diff(r)))
    # the window must end before the next beat's P wave, or at fast rates the T-end search reaches into the next beat
    pre, post = int(0.40 * FS), int(min(0.60 * FS, rr - 0.10 * FS))
    beats = [y[k - pre : k + post] for k in r if k - pre >= 0 and k + post <= len(y)]
    if len(beats) < 3:
        return np.nan, np.nan, np.nan
    m = np.median(np.stack(beats), 0)
    m = m - np.median(m[: int(0.05 * FS)])
    # the R peak of the median beat may be a negative deflection (e.g. V1): use the largest |slope| near the centre
    env = np.convolve(np.abs(np.gradient(m)), np.ones(10) / 10, "same")
    centre = pre
    win = slice(centre - int(0.08 * FS), centre + int(0.08 * FS))
    peak = win.start + int(np.argmax(env[win]))
    thr = frac_qrs * env[peak]
    on = peak
    while on > centre - int(0.15 * FS) and env[on] > thr:
        on -= 1
    off = peak
    while off < centre + int(0.20 * FS) and env[off] > thr:
        off += 1
    # QRS offset: continue past a second slope lobe (S wave) as long as the envelope rises again within 40 ms
    nxt = env[off : off + int(0.04 * FS)]
    if nxt.size and nxt.max() > 2 * thr:
        off = off + int(np.argmax(nxt))
        while off < centre + int(0.20 * FS) and env[off] > thr:
            off += 1
    qrs = (off - on) / FS * 1000
    # T end, tangent method
    seg = m[off + int(0.06 * FS) : min(len(m), centre + int(min(0.55 * FS, rr - 0.18 * FS)))]  # T ends before the next P wave
    qt = np.nan
    if seg.size > 20:
        tp = int(np.argmax(np.abs(seg)))
        sign = np.sign(seg[tp]) or 1.0
        d = np.gradient(seg) * sign
        after = d[tp:]
        if after.size > 5:
            k = tp + int(np.argmin(after))
            slope = d[k]
            if slope < 0:
                if T_END == "tangent":
                    t_end = k + (0 - seg[k] * sign) / slope  # where the tangent meets the baseline
                else:  # 'slope': where the descending limb's slope has fallen to 15 % of its steepest value
                    t_end = k
                    while t_end < len(d) - 1 and d[t_end] < 0.15 * slope:
                        t_end += 1
                qt = (off + int(0.06 * FS) + t_end - on) / FS * 1000
    # P onset
    bp, ap = butter(2, [0.5 / (FS / 2), 20 / (FS / 2)], "band")
    pm = filtfilt(bp, ap, m)
    pseg = slice(max(0, on - int(0.30 * FS)), on - int(0.02 * FS))
    penv = np.convolve(np.abs(np.gradient(pm)), np.ones(15) / 15, "same")[pseg]
    pr = np.nan
    if penv.size > 20:
        pk = int(np.argmax(penv))
        base = np.median(penv[: max(5, int(0.05 * FS))])
        level = base + frac_wave * (penv[pk] - base)
        j = pk
        while j > 0 and penv[j] > level:
            j -= 1
        # P onset is about one P-half-width before the first slope lobe crossing
        pr = (on - (pseg.start + j)) / FS * 1000 + 10
    return qrs, qt, pr


def median_beat_slope(x: np.ndarray) -> tuple[float, float, float]:
    global T_END
    T_END = "slope"
    try:
        return median_beat_intervals(x)
    finally:
        T_END = "tangent"


def main() -> None:
    import wfdb

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--leads", nargs="*", default=["II", "V1", "V5"])
    ap.add_argument("--out", default=str(ROOT / "data" / "delineator_check.csv"))
    args = ap.parse_args()
    db = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    clean = db[db[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].isna().all(1)]
    clean = clean[clean["strat_fold"] == 9]  # validation fold: never the test split
    sl = pd.read_csv(SL12, index_col="ecg_id")[["QRS_Dur_Global", "QT_Int_Global", "PR_Int_Global"]]
    ids = [i for i in clean.index if i in sl.index][: args.n]
    rows = []
    for k, i in enumerate(ids):
        sig, _ = wfdb.rdsamp(str(PTBXL / clean.loc[i, "filename_hr"]))
        for lead in args.leads:
            x = sig[:, LEADS.index(lead)].astype(float)
            for name, f in (("nk_dwt_raw", lambda v: nk_dwt(v, False)), ("median_beat", median_beat_intervals), ("median_beat_slope", median_beat_slope)):
                q, t, p = f(x)
                rows.append({"ecg_id": i, "lead": lead, "method": name, "qrs_ms": q, "qt_ms": t, "pr_ms": p,
                             "dev_qrs": sl.loc[i, "QRS_Dur_Global"], "dev_qt": sl.loc[i, "QT_Int_Global"], "dev_pr": sl.loc[i, "PR_Int_Global"]})
        if k % 25 == 0:
            print(k, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("bias (method - 12SL) median and MAE; n")
    for (lead, method), g in df.groupby(["lead", "method"]):
        parts = []
        for m, dv in (("qrs_ms", "dev_qrs"), ("pr_ms", "dev_pr"), ("qt_ms", "dev_qt")):
            d = (g[m] - g[dv]).dropna()
            parts.append(f"{m[:-3]} {d.median():+.0f} / {d.abs().mean():.0f} [{len(d)}]")
        print(f"{lead:>3} {method:<13}", " | ".join(parts))


if __name__ == "__main__":
    main()
