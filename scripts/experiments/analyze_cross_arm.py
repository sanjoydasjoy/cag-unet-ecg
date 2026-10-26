"""Tables and paired-bootstrap confidence intervals from eval_cross_arm.py output (per-record CSV).

RMSE of a group of records = sqrt(mean of per-record MSE) (same pooled definition as in training).
Comparisons are paired: both checkpoints saw the identical records and the identical noisy input, so the bootstrap
resamples records jointly. Reported: ratio = RMSE(model) / RMSE(reference); < 1 means the model is better.

Usage: python scripts/experiments/analyze_cross_arm.py per_record_val.csv --out report_val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0


def _rmse(mse: np.ndarray) -> float:
    return float(np.sqrt(np.mean(mse)))


def paired_ratio_ci(mse_a: np.ndarray, mse_b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """RMSE(a)/RMSE(b) with a 95 % percentile CI from resampling records jointly."""
    n = len(mse_a)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    ratios = np.sqrt(mse_a[idx].mean(axis=1)) / np.sqrt(mse_b[idx].mean(axis=1))
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return _rmse(mse_a) / _rmse(mse_b), float(lo), float(hi)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    idx = [str(i) if not isinstance(i, tuple) else " / ".join(map(str, i)) for i in df.index]
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or "", *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, (_, row) in zip(idx, df.iterrows()):
        cells = ["" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return chr(10).join(lines)


def short(name: str) -> str:
    """m2_rel_electrode_v1_w128_s0 -> m2_rel (train arm kept in its own column)."""
    parts = name.split("_")
    return "_".join(p for p in parts[: 2 if parts[1] == "rel" else 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", required=True, help="Output prefix (writes <out>.md and <out>.json)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["mse"] = df["out_rmse_mv"] ** 2
    df["in_mse"] = df["in_rmse_mv"] ** 2
    df["model"] = df["label"] if "label" in df.columns else df["checkpoint"].map(short)
    df["seed"] = df["checkpoint"].str.extract(r"_s(\d+)$", expand=False).fillna("0").astype(int)
    md: list[str] = [f"# Cross-arm evaluation ({df['split'].iloc[0]} split, {df['ecg_id'].nunique()} records per arm)\n"]
    result: dict = {}

    # 1. Matrix: RMSE (mV) per checkpoint x eval arm, with the no-denoising reference.
    matrix = df.groupby(["train_arm", "model", "seed", "eval_arm"])["mse"].apply(lambda s: _rmse(s.to_numpy())).unstack("eval_arm")
    raw = df.drop_duplicates(["eval_arm", "ecg_id"]).groupby("eval_arm")["in_mse"].apply(lambda s: _rmse(s.to_numpy()))
    matrix.loc[("-", "no denoising (input)", 0), :] = raw.reindex(matrix.columns).to_numpy()
    md += ["## 1. RMSE in mV (lower is better); rows = trained model, columns = noise it is tested on\n", md_table(matrix), ""]
    result["rmse_matrix_mv"] = {f"{a}/{m}/s{sd}": row.dropna().round(6).to_dict() for (a, m, sd), row in matrix.iterrows()}

    # 2. Paired comparisons against R0 trained on the same arm, on every eval arm.
    md += ["## 2. Each model vs the plain model (R0) trained on the same arm: RMSE ratio, 95 % paired-bootstrap CI\n",
           "Ratio < 1 = better than R0. A CI that contains 1 means the difference is not distinguishable from noise "
           "(single seed: the CI covers the choice of records, NOT seed-to-seed variation).\n",
           "Each model is paired with R0 of the SAME seed (baselines with R0 seed 0).\n",
           "| train arm | model | seed | eval arm | ratio | 95 % CI | significant |", "|---|---|---|---|---|---|---|"]
    comps = []
    for (tarm, seed), g in df.groupby(["train_arm", "seed"]):
        r0 = g[g["model"] == "m0"]
        if r0.empty:
            r0 = df[(df.train_arm == tarm) & (df.model == "m0") & (df.seed == 0)]
        for model, gm in g.groupby("model"):
            if model == "m0" or r0.empty:
                continue
            for earm in sorted(gm["eval_arm"].unique()):
                a = gm[gm.eval_arm == earm].sort_values("ecg_id")["mse"].to_numpy()
                b = r0[r0.eval_arm == earm].sort_values("ecg_id")["mse"].to_numpy()
                ratio, lo, hi = paired_ratio_ci(a, b)
                sig = "yes (better)" if hi < 1 else ("yes (worse)" if lo > 1 else "no")
                md.append(f"| {tarm} | {model} | {seed} | {earm}{' (in-domain)' if earm == tarm else ''} | {ratio:.3f} | [{lo:.3f}, {hi:.3f}] | {sig} |")
                comps.append(dict(train_arm=tarm, model=model, seed=int(seed), eval_arm=earm, ratio=ratio, lo=lo, hi=hi))
    result["paired_vs_r0"] = comps
    md.append("")

    # 3. Same-arm comparison across training arms: does training on arm X transfer to arm Y?  (R3 only)
    r3 = df[(df["model"] == "m2_rel") & (df["seed"] == 0)]
    if r3["train_arm"].nunique() > 1:
        md += ["## 3. Proposed model (R3): which training arm transfers best?\n",
               "Ratio = RMSE of the model trained on the row arm / RMSE of the model trained on the test arm itself.\n",
               "| eval arm | trained on | ratio | 95 % CI |", "|---|---|---|---|"]
        for earm in sorted(r3.eval_arm.unique()):
            ref = r3[(r3.eval_arm == earm) & (r3.train_arm == earm)].sort_values("ecg_id")["mse"].to_numpy()
            if len(ref) == 0:
                continue
            for tarm in sorted(r3.train_arm.unique()):
                if tarm == earm:
                    continue
                a = r3[(r3.eval_arm == earm) & (r3.train_arm == tarm)].sort_values("ecg_id")["mse"].to_numpy()
                ratio, lo, hi = paired_ratio_ci(a, ref)
                md.append(f"| {earm} | {tarm} | {ratio:.3f} | [{lo:.3f}, {hi:.3f}] |")
        md.append("")

    # 4. Where does the error come from?  Records split by simulator severity (quartiles of mean lead severity).
    md += ["## 4. Error by noise severity (quartiles of the simulator's mean lead severity), electrode-arm test data\n"]
    e = df[df.eval_arm == "electrode"].copy()
    if not e.empty:
        e["q"] = e.groupby("checkpoint")["sev_mean"].transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1 mild", "Q2", "Q3", "Q4 severe"]))
        t = e.groupby(["train_arm", "model", "seed", "q"], observed=True)["mse"].apply(lambda s: _rmse(s.to_numpy())).unstack("q")
        md += [md_table(t), ""]
        top = e.groupby("checkpoint")["mse"].apply(lambda s: float(np.sort(s.to_numpy())[-max(1, len(s) // 20):].sum() / s.sum()))
        md += ["Share of the total squared error that comes from the worst 5 % of records (a high share means a few "
               "catastrophic records dominate the RMSE):\n", md_table(top.round(3).to_frame("worst-5%-share")), ""]
        result["worst5pct_share_electrode"] = top.round(4).to_dict()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
