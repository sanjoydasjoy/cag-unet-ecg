"""Find repeat photos of the same printout from the digitized signals.

Fingerprint of one sheet: the R-peak times of its 10 s signal (identical on two photos of one printout, up to a shift)
and its median-beat shapes. Two sheets match when, after the best shift, nearly all beats line up within 30 ms and the
beat shapes correlate. Calibrated on the GE sheets, where repeat photos are known from identical printed device values
(private/transcription_GE.csv, dup_group). An image descriptor was tried first and failed: the printed grid makes all
sheets look alike.

GE: rhythm strip of the published digitizer (data/signals_oed). EDAN SE-12: our digitizer (data/signals), 12 leads x 10 s;
the lead whose peak count is the median over leads is used for timing.

  python scripts/find_duplicates.py
"""

from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FS = 500
TOL = int(0.03 * FS)


def peaks(x: np.ndarray) -> np.ndarray:
    import neurokit2 as nk

    g = np.isfinite(x)
    if g.mean() < 0.7:
        return np.array([], int)
    x = np.interp(np.arange(len(x)), np.nonzero(g)[0], x[g])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return np.asarray(nk.ecg_peaks(nk.ecg_clean(x, sampling_rate=FS), sampling_rate=FS)[1]["ECG_R_Peaks"], int)
        except Exception:  # noqa: BLE001
            return np.array([], int)


def template(x: np.ndarray, r: np.ndarray) -> np.ndarray | None:
    g = np.isfinite(x)
    if g.mean() < 0.7 or len(r) < 3:
        return None
    x = np.interp(np.arange(len(x)), np.nonzero(g)[0], x[g])
    b = [x[k - 100 : k + 150] for k in r if k >= 100 and k + 150 <= len(x)]
    if len(b) < 2:
        return None
    t = np.median(b, 0)
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-9)


def fingerprint(stem: str, layout: str) -> dict | None:
    import external_validation as ev

    if layout == "3x4+1":
        _s, strip = ev.load_signals(ROOT / "data" / "signals_oed", stem)
        if strip is None:
            return None
        r = peaks(strip)
        return {"r": r, "t": template(strip, r)}
    s, _ = ev.load_signals(ROOT / "data" / "signals", stem)
    if s is None:
        return None
    per = [peaks(s[:, j]) for j in range(s.shape[1])]
    counts = np.array([len(p) for p in per])
    if (counts >= 3).sum() < 3:
        return None
    med = np.median(counts[counts >= 3])
    j = int(np.argmin(np.abs(counts - med) + (counts < 3) * 1000))
    return {"r": per[j], "t": template(s[:, j], per[j])}


def aligned_share(ra: np.ndarray, rb: np.ndarray, shift: int) -> float:
    moved = ra + shift
    hits = sum(np.min(np.abs(rb - k)) <= TOL for k in moved if 0 <= k < 5000)
    return hits / max(len(ra), len(rb))


def match(a: dict, b: dict) -> tuple[float, float, float, float]:
    """(share of beats aligned within 30 ms at any shift, the best shift in ms, share aligned at a shift of at most 60 ms,
    beat-shape correlation). Two photos of one printout show the same 10 s window, so their beats align without a shift;
    two recordings of a regular rhythm align at some shift by chance."""
    ra, rb = a["r"], b["r"]
    if len(ra) < 3 or len(rb) < 3 or abs(len(ra) - len(rb)) > 2:
        return 0.0, np.nan, 0.0, 0.0
    best, best_shift, near = 0.0, np.nan, 0.0
    for shift in np.unique((rb[:, None] - ra[None, :]).ravel()):
        v = aligned_share(ra, rb, int(shift))
        if v > best or (v == best and abs(shift) < abs(best_shift)):
            best, best_shift = v, shift
        if abs(shift) <= 0.06 * FS:
            near = max(near, v)
    shape = float(np.dot(a["t"], b["t"])) if a["t"] is not None and b["t"] is not None else 0.0
    return best, best_shift / FS * 1000, near, shape


def main() -> None:
    meta = pd.read_csv(ROOT / "data" / "metadata.csv", keep_default_na=False)
    ids = pd.read_csv(ROOT / "private" / "id_map.csv")
    meta = meta.merge(ids[["id", "original_file", "batch"]], on=["id", "batch"], how="left")
    meta["stem"] = [("old_" if b == "old" and (ROOT / "data" / "signals" / f"old_{Path(f).stem}.npz").exists() else "") + Path(f).stem
                    for f, b in zip(meta["original_file"], meta["batch"])]
    ge = {r["id"]: r["dup_group"] for r in csv.DictReader(open(ROOT / "private" / "transcription_GE.csv", encoding="utf-8"))}
    fp = {}
    for rid, stem, layout in zip(meta["id"], meta["stem"], meta["layout"]):
        f = fingerprint(stem, layout)
        if f is not None and len(f["r"]) >= 3:
            fp[rid] = (layout, f)
    print(f"fingerprints: {len(fp)} of {len(meta)} sheets")
    rows = []
    keys = sorted(fp)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if fp[a][0] != fp[b][0]:
                continue
            t, sh, near, s = match(fp[a][1], fp[b][1])
            if t >= 0.6:
                rows.append({"id_a": a, "id_b": b, "layout": fp[a][0], "timing": round(t, 3), "shift_ms": round(sh), "timing_noshift": round(near, 3), "shape": round(s, 3)})
    df = pd.DataFrame(rows)
    df["ge_known"] = [("yes" if ge.get(a) and ge.get(a) == ge.get(b) else "no") if l == "3x4+1" else "" for a, b, l in zip(df.id_a, df.id_b, df.layout)]
    # calibration: how many known GE repeat pairs have fingerprints, and how they score
    known = [(a, b) for a in ge for b in ge if a < b and ge[a] and ge[a] == ge[b] and a in fp and b in fp]
    got = df[df.ge_known == "yes"]
    print(f"GE known repeat pairs with fingerprints: {len(known)}; found with timing >= 0.6: {len(got)}")
    print(got[["timing", "shift_ms", "timing_noshift", "shape"]].describe().round(3).to_string())
    print("GE pairs NOT known as repeats, timing >= 0.6:")
    print(df[(df.layout == "3x4+1") & (df.ge_known == "no")].sort_values("timing", ascending=False).head(15).to_string(index=False))
    df.sort_values(["layout", "timing", "shape"], ascending=[True, False, False]).to_csv(ROOT / "private" / "duplicate_pairs.csv", index=False)
    print("SE-12 candidate pairs (timing >= 0.6):")
    print(df[df.layout == "12x1"].sort_values("timing", ascending=False).head(40).to_string(index=False))


if __name__ == "__main__":
    main()
