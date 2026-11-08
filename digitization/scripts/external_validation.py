"""External cohort analysis of the Bangladeshi paper ECGs, in the form ECG papers usually report an external cohort (secondary analysis).

1. Cohort: sheets per printer and batch, age, sex, the device's final statement.
2. Digitization quality: share of each displayed lead recovered, Einthoven (I + III = II) and Goldberger (aVR + aVL + aVF = 0) residuals, share of
   usable sheets, for the published digitizer (Open-ECG-Digitizer) and our classical one.
3. Agreement with the device's printed measurements (heart rate, PR, QRS, QT, QTc): bias and 95 % limits of agreement (Bland-Altman) and the
   two-way random, absolute-agreement, single-measure intraclass correlation ICC(A,1), with bootstrap intervals over sheets.
   Measured on the 10 s rhythm strip; the device measures on all 12 leads, so a bias is expected and is reported, not removed.
Reference values are the transcribed ones in private/transcription_GE.csv (checked = yes: by a person; checked = read: by a vision-language model from measurement-block crops, see merge_transcription.py). Without any, the OCR values are used and
the report says UNVERIFIED in every heading, because OCR misreads printed numbers (STRATEGY.md).

  python scripts/external_validation.py --out data/external_report.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "src"))

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 500
MEASURES = ("heart_rate", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms")
N_BOOT = 2000
USABLE_EINTHOVEN_CORR = 0.7  # a sheet is usable when its limb leads obey Einthoven's law this well and >= 90 % of the shown signal was recovered


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1) of McGraw and Wong (= ICC(2,1) of Shrout and Fleiss): two-way random effects, absolute agreement, single measurement."""
    data = np.stack([x, y], axis=1).astype(float)
    n, k = data.shape
    grand = data.mean()
    ms_rows = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand
    ms_err = (resid ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n))


def bland_altman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Bias (x - y) and the 95 % limits of agreement."""
    d = x - y
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return bias, bias - 1.96 * sd, bias + 1.96 * sd


def agreement(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 10:
        return {"n": int(len(x))}
    bias, lo, hi = bland_altman(x, y)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        boots.append((icc_a1(x[i], y[i]), float((x[i] - y[i]).mean())))
    b = np.array(boots)
    return {"n": int(len(x)), "bias": bias, "bias_ci": np.percentile(b[:, 1], [2.5, 97.5]), "loa": (lo, hi), "icc": icc_a1(x, y),
            "icc_ci": np.percentile(b[:, 0], [2.5, 97.5]), "mae": float(np.abs(x - y).mean())}


def limb_checks(s: np.ndarray) -> tuple[float, float]:
    """Einthoven correlation and Goldberger residual (mV) on the samples where the leads exist."""
    i, ii, iii, avr, avl, avf = (s[:, LEADS.index(n)] for n in LEADS[:6])
    a, b = i + iii, ii
    g = np.isfinite(a) & np.isfinite(b)
    corr = float(np.corrcoef(a[g] - a[g].mean(), b[g] - b[g].mean())[0, 1]) if g.sum() > 200 and a[g].std() > 1e-6 and b[g].std() > 1e-6 else np.nan
    tot = avr + avl + avf
    gs = np.isfinite(tot)
    return corr, float(np.sqrt(np.mean((tot[gs] - tot[gs].mean()) ** 2))) if gs.sum() > 200 else np.nan


def shown_coverage(s: np.ndarray, layout: str) -> float:
    """Share of the signal the sheet shows that was recovered: 3x4 sheets show 2.5 s of each lead (25 %), 12x1 sheets 10 s."""
    shown = 0.25 if layout == "3x4+1" else 1.0
    return float(np.isfinite(s).mean() / shown)


def intervals_from_strip(x: np.ndarray, method: str = "median_beat") -> dict:
    """Heart rate and PR, QRS, QT, QTc (Bazett) of one 10 s lead.

    median_beat (primary): median beat, slope-envelope QRS limits, slope-threshold T end (scripts/delineator_check.py). Chosen on
    clean PTB-XL validation records against GE 12SL, because the thesis's neurokit DWT delineator ('nk_dwt', kept as a
    sensitivity row) lengthens QRS and shortens PR on smooth traces, and digitized traces are smooth."""
    from check_printed import heart_rate
    from delineator_check import median_beat_slope
    from thesis_pipeline.evaluation.real_noise_metrics import LEAD_II, lead_ii_intervals_ms

    out = {m: np.nan for m in MEASURES}
    good = np.isfinite(x)
    if good.mean() < 0.8:
        return out
    out["heart_rate"] = heart_rate(x)
    x = np.interp(np.arange(len(x)), np.nonzero(good)[0], x[good])
    if method == "median_beat":
        out["qrs_ms"], out["qt_ms"], out["pr_ms"] = median_beat_slope(x)
    else:
        twelve = np.zeros((len(x), 12))
        twelve[:, LEAD_II] = x
        out["qrs_ms"], out["qt_ms"], out["pr_ms"] = lead_ii_intervals_ms(twelve, FS)
    if np.isfinite(out["qt_ms"]) and np.isfinite(out["heart_rate"]):
        out["qtc_ms"] = out["qt_ms"] / np.sqrt(60.0 / out["heart_rate"])
    return out


def load_signals(folder: Path, stem: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """12-lead signals (5000, 12) and the 10 s rhythm strip, from either digitizer's files."""
    path = folder / f"{stem}.npz"
    if not path.exists():
        return None, None
    z = np.load(path, allow_pickle=False)
    s = z["signals"][:5000, :12].astype(float)
    strip = None
    if "rhythm" in z.files and z["rhythm"].size:
        strip = z["rhythm"].astype(float)
    elif "rows" in z.files and z["rows"].size and z["rows"].shape[0] == 4:  # published tool: the rhythm strip is the last printed row
        row = z["rows"][-1].astype(float)
        strip = np.interp(np.linspace(0, len(row) - 1, 5000), np.arange(len(row)), row) if len(row) != 5000 else row
    return s, strip


def fmt_ci(v: float, ci, d: int = 2) -> str:
    return f"{v:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--published", default=str(ROOT / "data/signals_oed"))
    ap.add_argument("--ours", default=str(ROOT / "data/signals"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    meta = pd.read_csv(ROOT / "data/metadata.csv", keep_default_na=False)
    ids = pd.read_csv(ROOT / "private/id_map.csv")
    meta = meta.merge(ids[["id", "original_file", "batch"]], on=["id", "batch"], how="left")
    meta["stem"] = [("old_" if b == "old" and (Path(args.ours) / f"old_{Path(f).stem}.npz").exists() else "") + Path(f).stem
                    for f, b in zip(meta["original_file"], meta["batch"])]
    ref = pd.read_csv(ROOT / "private/transcription_GE.csv", keep_default_na=False)
    status = ref["checked"].str.lower()
    checked = ref[status.isin(("yes", "y", "1", "read"))]
    verified = len(checked) > 0
    n_human, n_model = int(status.isin(("yes", "y", "1")).sum()), int((status == "read").sum())
    tag = "" if verified else " (UNVERIFIED: OCR values, not human-checked)"
    ref = checked if verified else ref
    ref = ref.set_index("id")
    # repeat photos of one printout (identical printed values, see merge_transcription.py) count once in the agreement statistics
    dup = ref["dup_group"].astype(str) if "dup_group" in ref else pd.Series("", index=ref.index)
    unique_ref = ref[(dup == "") | (dup == ref.index.to_series())]
    source = (f"transcribed from crops of the printed measurement block: {n_model} sheets read by a vision-language model, "
              f"{n_human} by a person; every QTc agreeing with Bazett from the printed QT and rate/RR within 5 ms is a consistency check "
              f"(see bazett_diff_ms); repeat photos of one printout: {int((dup != '').sum())} sheets in {dup[dup != ''].nunique()} groups, counted once"
              if verified else "OCR only, NOT human-checked")

    lines = ["# Bangladeshi paper ECGs: external cohort analysis (secondary)", "",
             f"Reference values: {source}. Identifiers in this file are study ids only.", ""]
    # 1. cohort
    lines += [f"## 1. Cohort{tag}", "", "| printer | sheets | age, mean (SD) [n] | female / male [n] | device final statement N / B / A |", "|---|---|---|---|---|"]
    for layout, name in (("3x4+1", "GE MAC (3x4 + rhythm)"), ("12x1", "EDAN SE-12 (12x1)")):
        g = meta[meta["layout"] == layout]
        r = ref.reindex(g["id"]) if layout == "3x4+1" else g.set_index("id")
        age = pd.to_numeric(r["age_years"], errors="coerce").dropna()
        sex = r["sex"].astype(str)
        st = r["final_statement"].astype(str).str.upper().str[:1] if "final_statement" in r else pd.Series(dtype=str)
        lines.append(f"| {name} | {len(g)} | {age.mean():.1f} ({age.std():.1f}) [{len(age)}] | {int((sex == 'F').sum())} / {int((sex == 'M').sum())} [{int(sex.isin(['F', 'M']).sum())}] | "
                     f"{int((st == 'N').sum())} / {int((st == 'B').sum())} / {int((st == 'A').sum())} |")
    lines.append("")

    # 2. digitization quality
    lines += ["## 2. Digitization quality (reference-free)", "",
              f"Usable = at least 90 % of the shown signal recovered and Einthoven correlation >= {USABLE_EINTHOVEN_CORR}.", "",
              "| printer | digitizer | sheets with output | recovered share of shown signal, median | Einthoven correlation, median [IQR] | Goldberger residual mV, median | usable |",
              "|---|---|---|---|---|---|---|"]
    rows = []
    for layout in ("3x4+1", "12x1"):
        g = meta[meta["layout"] == layout]
        for label, folder in (("published (Open-ECG-Digitizer)", Path(args.published)), ("ours (classical)", Path(args.ours))):
            q = []
            for rid, stem in zip(g["id"], g["stem"]):
                s, strip = load_signals(folder, stem)
                if s is None:
                    continue
                corr, gold = limb_checks(s)
                cov = shown_coverage(s, layout)
                q.append({"id": rid, "digitizer": label, "layout": layout, "coverage": cov, "einthoven_corr": corr, "goldberger_mv": gold,
                          "usable": bool(cov >= 0.9 and np.isfinite(corr) and corr >= USABLE_EINTHOVEN_CORR)})
            if not q:
                lines.append(f"| {layout} | {label} | 0 of {len(g)} | - | - | - | - |")
                continue
            d = pd.DataFrame(q)
            rows.append(d)
            e = d["einthoven_corr"]
            lines.append(f"| {layout} | {label} | {len(d)} of {len(g)} | {d['coverage'].median():.2f} | {e.median():.2f} [{e.quantile(.25):.2f}, {e.quantile(.75):.2f}] | "
                         f"{d['goldberger_mv'].median():.3f} | {int(d['usable'].sum())} ({d['usable'].mean():.0%}) |")
    lines.append("")
    quality = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    # 3. agreement with the device
    lines += [f"## 3. Agreement with the device's printed measurements, GE sheets{tag}", "",
              "Digitized: 10 s rhythm strip of usable sheets, one printout counted once. Delineator: median_beat (primary, chosen on PTB-XL against 12SL); nk_dwt = the thesis's neurokit DWT delineator, sensitivity only. Bias = digitized minus device (device values are global, from all 12 leads).", "",
              "| digitizer | delineator | measure | n | bias [95 % CI] | 95 % limits of agreement | mean absolute difference | ICC(A,1) [95 % CI] |", "|---|---|---|---|---|---|---|---|"]
    ge = meta[meta["layout"] == "3x4+1"]
    measured = []
    for label, folder in (("published", Path(args.published)), ("ours", Path(args.ours))):
        usable = set(quality[(quality["digitizer"].str.startswith(label)) & quality["usable"]]["id"]) if len(quality) else set()
        for rid, stem in zip(ge["id"], ge["stem"]):
            if rid not in usable or rid not in unique_ref.index:
                continue
            _s, strip = load_signals(folder, stem)
            if strip is None:
                continue
            for method in ("median_beat", "nk_dwt"):
                m = intervals_from_strip(strip, method)
                m.update(id=rid, digitizer=label, method=method)
                measured.append(m)
        for method in ("median_beat", "nk_dwt"):
            mdf = pd.DataFrame([m for m in measured if m["digitizer"] == label and m["method"] == method])
            for col in MEASURES:
                if method == "nk_dwt" and col == "heart_rate":
                    continue
                if mdf.empty:
                    continue
                x = mdf.set_index("id")[col].astype(float)
                y = pd.to_numeric(unique_ref.reindex(x.index)[col], errors="coerce")
                a = agreement(x.to_numpy(), y.to_numpy(), rng)
                if a.get("n", 0) < 10:
                    lines.append(f"| {label} | {method} | {col} | {a.get('n', 0)} | too few | - | - | - |")
                    continue
                lines.append(f"| {label} | {method} | {col} | {a['n']} | {fmt_ci(a['bias'], a['bias_ci'], 1)} | {a['loa'][0]:.1f} to {a['loa'][1]:.1f} | {a['mae']:.1f} | {fmt_ci(a['icc'], a['icc_ci'])} |")
    lines.append("")
    # reference: the same delineator on ORIGINAL 500 Hz PTB-XL lead II (clean, validation fold) against GE 12SL global values
    ref_file = ROOT / "data" / "delineator_check.csv"
    if ref_file.exists():
        dc = pd.read_csv(ref_file)
        dc = dc[(dc["lead"] == "II") & (dc["method"] == "median_beat_slope")]
        lines += ["Reference row, no digitization: the same delineator on original PTB-XL lead II (clean records, validation fold 9) against "
                  "GE 12SL global values (PTB-XL+). Digitized agreement close to this row means digitization adds little error.", "",
                  "| source | measure | n | bias [95 % CI] | 95 % limits of agreement | mean absolute difference | ICC(A,1) [95 % CI] |", "|---|---|---|---|---|---|---|"]
        for col, dv in (("pr_ms", "dev_pr"), ("qrs_ms", "dev_qrs"), ("qt_ms", "dev_qt")):
            a = agreement(dc[col].to_numpy(float), dc[dv].to_numpy(float), rng)
            lines.append(f"| PTB-XL original, n records {dc['ecg_id'].nunique()} | {col} | {a['n']} | {fmt_ci(a['bias'], a['bias_ci'], 1)} | {a['loa'][0]:.1f} to {a['loa'][1]:.1f} | {a['mae']:.1f} | {fmt_ci(a['icc'], a['icc_ci'])} |")
        lines.append("")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if len(quality):
        quality.to_csv(Path(args.out).with_name("external_quality.csv"), index=False)
    if measured:
        pd.DataFrame(measured).to_csv(Path(args.out).with_name("external_intervals.csv"), index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
