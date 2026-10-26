"""Tables for the real-noise evaluation (eval_real_noise.py output), with paired-bootstrap CIs over records.

1. Per model: lead consistency, remaining beat residual (relative to the input), QRS amplitude preservation, and
   interval agreement with the device algorithms (GE 12SL and Uni-G from PTB-XL+) for QRS / QT / PR.
2. Interval error of each model minus that of the unprocessed input (negative = the model makes the intervals agree
   better with the device measurement), 95 % CI.
3. Same model, different training noise: is the electrode-trained (or mixed-trained) model better on REAL noise than
   the additive-trained one?  (Tier 3 question of the research lock.)
4. Reliability outputs vs the PTB-XL per-lead noise annotations: AUROC (records with fully resolved annotations).

The device intervals were measured on the same noisy recording by GE 12SL / Uni-G from all 12 leads; they are a
reference, not ground truth. The same lead II delineator (neurokit2) is used for the input and every output, so its
own bias is common to all rows and the comparisons between rows are fair.

Usage: python scripts/experiments/analyze_real_noise.py real_dev.csv --ptbxl-plus-dir <dir with features/> --out report_real
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
INTERVALS = (("qrs_ms", "QRS_Dur_Global"), ("qt_ms", "QT_Int_Global"), ("pr_ms", "PR_Int_Global"))
MIN_ROWS_PTBXL_PLUS = 20000  # the full feature tables have ~21.8 k rows; fewer means a truncated download
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def md_table(df: pd.DataFrame) -> str:
    idx = [str(i) if not isinstance(i, tuple) else " / ".join(map(str, i)) for i in df.index]
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or "", *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, (_, row) in zip(idx, df.iterrows()):
        cells = ["" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return chr(10).join(lines)


def load_device_intervals(ptbxl_plus_dir: Path | None) -> tuple[pd.DataFrame | None, str]:
    if ptbxl_plus_dir is None:
        return None, "PTB-XL+ not given, interval comparison skipped"
    frames, notes = [], []
    for algo, fname in (("12sl", "12sl_features.csv"), ("unig", "unig_features.csv")):
        f = Path(ptbxl_plus_dir) / "features" / fname
        if not f.exists():
            notes.append(f"{fname} missing")
            continue
        d = pd.read_csv(f)
        if len(d) < MIN_ROWS_PTBXL_PLUS:
            notes.append(f"{fname} has only {len(d)} rows (truncated download), not used")
            continue
        keep = d[["ecg_id", *[c for _, c in INTERVALS]]].copy()
        keep["ecg_id"] = keep["ecg_id"].astype(int)
        frames.append(keep.rename(columns={c: f"{algo}_{c}" for _, c in INTERVALS}).set_index("ecg_id"))
    if not frames:
        return None, "; ".join(notes) or "no PTB-XL+ tables"
    return pd.concat(frames, axis=1), "; ".join(notes) or "12SL and Uni-G loaded"


def paired_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """mean(a - b) with a 95 % bootstrap CI over records (a, b aligned, NaN pairs dropped)."""
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    if d.size < 10:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--ptbxl-plus-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    df = pd.read_csv(args.csv)
    df["seed"] = df["checkpoint"].str.extract(r"_s(\d+)$", expand=False).fillna("0").astype(int)
    df.loc[df.label == "input", "seed"] = 0
    df["row"] = np.where(df.label == "input", "input (device filter only)",
                         df.train_arm.astype(str) + " / " + df.label.astype(str) + " / s" + df.seed.astype(str))
    dev, dev_note = load_device_intervals(Path(args.ptbxl_plus_dir) if args.ptbxl_plus_dir else None)
    n_rec = df.ecg_id.nunique()
    md = [f"# Real-noise evaluation ({df.split.iloc[0]}, {n_rec} real noisy records)\n", f"Device intervals: {dev_note}.\n"]
    result: dict = {"n_records": int(n_rec), "device_intervals": dev_note}

    inp = df[df.label == "input"].set_index("ecg_id")
    # 1. Summary per model.
    rows = {}
    for row_name, g in df.groupby("row", sort=False):
        g = g.set_index("ecg_id")
        r = {
            "lead consistency mV (median)": float(g.lead_consistency_mv.median()),
            "beat residual / input (median)": float((g.beat_residual_mv / inp.beat_residual_mv.reindex(g.index)).median()),
            "QRS amplitude kept (median ratio)": float(g.qrs_amp_ratio.median()),
            "QT delineation failed (%)": 100.0 * float(g.qt_ms.isna().mean()),
        }
        if dev is not None:
            for ours, theirs in INTERVALS:
                for algo in ("12sl", "unig"):
                    col = f"{algo}_{theirs}"
                    if col in dev.columns:
                        diff = (g[ours] - dev[col].reindex(g.index)).abs()
                        r[f"|{ours[:-3].upper()} - {algo}| ms (median)"] = float(diff.median())
        rows[row_name] = r
    t1 = pd.DataFrame(rows).T
    md += ["## 1. Summary per model (input row = no denoising)\n", md_table(t1), ""]
    result["summary"] = t1.round(5).to_dict(orient="index")

    # 2. Interval error vs the input (paired over records).
    if dev is not None:
        md += ["## 2. Interval error of the model minus that of the input (ms; negative = closer to the device value)\n",
               "| model | interval | vs | mean diff | 95 % CI |", "|---|---|---|---|---|"]
        comps = []
        for row_name, g in df[df.label != "input"].groupby("row", sort=False):
            g = g.set_index("ecg_id")
            for ours, theirs in INTERVALS:
                for algo in ("12sl", "unig"):
                    col = f"{algo}_{theirs}"
                    if col not in dev.columns:
                        continue
                    ref = dev[col]
                    e_model = (g[ours] - ref.reindex(g.index)).abs().to_numpy()
                    e_input = (inp[ours].reindex(g.index) - ref.reindex(g.index)).abs().to_numpy()
                    m, lo, hi = paired_diff_ci(e_model, e_input, rng)
                    md.append(f"| {row_name} | {ours[:-3].upper()} | {algo} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
                    comps.append(dict(model=row_name, interval=ours, ref=algo, diff=m, lo=lo, hi=hi))
        result["interval_vs_input"] = comps
        md.append("")

    # 3. Training-noise comparison on REAL noise, same model type and seed.
    md += ["## 3. Same model, different training noise (Tier 3): metric(train arm) - metric(additive-trained)\n",
           "Negative = better than the additive-trained model on real noise. Beat residual in mV; intervals |error| vs 12SL in ms.\n",
           "| model | seed | trained on | beat residual diff | 95 % CI | QT error diff | 95 % CI |", "|---|---|---|---|---|---|---|"]
    tier3 = []
    mdl = df[df.label != "input"]
    for (label, seed), g in mdl.groupby(["label", "seed"]):
        if "baseline" not in set(g.train_arm):
            continue
        base = g[g.train_arm == "baseline"].set_index("ecg_id")
        for tarm in sorted(set(g.train_arm) - {"baseline"}):
            other = g[g.train_arm == tarm].set_index("ecg_id").reindex(base.index)
            br = paired_diff_ci(other.beat_residual_mv.to_numpy(), base.beat_residual_mv.to_numpy(), rng)
            if dev is not None and "12sl_QT_Int_Global" in dev.columns:
                ref = dev["12sl_QT_Int_Global"].reindex(base.index)
                qt = paired_diff_ci((other.qt_ms - ref).abs().to_numpy(), (base.qt_ms - ref).abs().to_numpy(), rng)
            else:
                qt = (float("nan"),) * 3
            md.append(f"| {label} | {seed} | {tarm} | {br[0]:+.4f} | [{br[1]:+.4f}, {br[2]:+.4f}] | {qt[0]:+.2f} | [{qt[1]:+.2f}, {qt[2]:+.2f}] |")
            tier3.append(dict(model=label, seed=int(seed), train_arm=tarm, beat_residual_diff=br, qt_err_diff=qt))
    result["tier3_vs_additive"] = tier3
    md.append("")

    # 4. Reliability vs annotations.
    rel_cols = [f"rel_{n}" for n in LEADS]
    lab_cols = [f"noisy_{n}" for n in LEADS]
    md += ["## 4. Reliability output vs PTB-XL per-lead noise annotations (lead-level AUROC, resolved records)\n",
           "| model | AUROC | 95 % CI | annotated noisy leads | records |", "|---|---|---|---|---|"]
    rel_res = []
    for row_name, g in df[df.label != "input"].groupby("row", sort=False):
        g = g[g.labels_resolved == 1]
        if g[rel_cols].isna().all().all() or g.empty:
            continue
        s = g[rel_cols].to_numpy(float)
        y = g[lab_cols].to_numpy(int)
        a = auroc(s.ravel(), y.ravel())
        boots = []
        for _ in range(500):
            i = rng.integers(0, len(g), len(g))
            boots.append(auroc(s[i].ravel(), y[i].ravel()))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        md.append(f"| {row_name} | {a:.3f} | [{lo:.3f}, {hi:.3f}] | {int(y.sum())} | {len(g)} |")
        rel_res.append(dict(model=row_name, auroc=a, lo=float(lo), hi=float(hi), n_pos=int(y.sum()), n_records=len(g)))
    result["reliability_auroc"] = rel_res
    md.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(chr(10).join(md), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(chr(10).join(md))


if __name__ == "__main__":
    main()
