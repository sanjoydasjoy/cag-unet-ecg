"""Robust per-record and real-noise analyses that the first reports do not contain (written after the first full evaluation).

Why: the pooled RMSE (the locked primary metric) is dominated by a few catastrophic records (47-58 % of the squared
error comes from the worst 5 % of records), so differences of a few percent are invisible in its bootstrap interval even
when most records improve. This script adds, with paired bootstrap CIs over records:
  1. in-domain comparison on the arm each model was trained on: pooled RMSE, mean / median / 95 %-trimmed per-record RMSE,
     win rate and ratios against the plain model R0 (label m0) of the same arm, and ratios by noise-severity quartile
  2. real noise: beat-residual ratio to the input per model, paired differences (same model trained on another arm vs
     additive-trained; proposed vs plain), lead consistency, QRS amplitude kept
  3. reliability output vs PTB-XL per-lead noise annotations: pooled, per-lead, and within-record AUROC

EXPLORATORY: these metrics were chosen after the first validation results were seen. They become confirmatory only when
fixed in the research lock before new seeds / the test split are evaluated.

  python scripts/experiments/analyze_extra.py --cross cross_val.csv --real real_dev.csv --out report_extra.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

N_BOOT = 2000
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def boot_ci(stat, a: np.ndarray, b: np.ndarray | None, rng: np.random.Generator, n: int = N_BOOT) -> tuple[float, float, float]:
    """stat(a[, b]) with a 95 % bootstrap CI over paired records."""
    point = stat(a) if b is None else stat(a, b)
    m = len(a)
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        vals[i] = stat(a[idx]) if b is None else stat(a[idx], b[idx])
    return float(point), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pooled(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fmt(p: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{p:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def md(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def boot_draws(stat, a: np.ndarray, b: np.ndarray | None, rng: np.random.Generator, n: int = N_BOOT) -> tuple[float, np.ndarray]:
    """Like boot_ci but returns the point estimate and all bootstrap draws (for one-sided p-values)."""
    point = stat(a) if b is None else stat(a, b)
    m = len(a)
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        vals[i] = stat(a[idx]) if b is None else stat(a[idx], b[idx])
    return float(point), vals


def holm_reject(pvals: list[float], alpha: float = 0.025) -> list[bool]:
    """Holm step-down at one-sided level alpha (0.025 one-sided = the 95 % two-sided interval)."""
    order = np.argsort(pvals)
    reject = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            reject[i] = True
        else:
            break
    return reject


def within_record_auroc(g: pd.DataFrame) -> np.ndarray:
    """Per-record AUROC of the reliability scores against the PTB-XL lead noise annotation (records with both kinds of leads)."""
    mat_s = np.stack([g[f"rel_{l}"].to_numpy() for l in LEADS], axis=1)
    mat_y = np.stack([g[f"noisy_{l}"].to_numpy() for l in LEADS], axis=1)
    return np.array([auroc(s, y) for s, y in zip(mat_s, mat_y) if 0 < y.sum() < len(LEADS)])


def standard_table(cross: pd.DataFrame) -> str:
    """The metrics denoising papers report: mean +- SD over records, per training and evaluation arm; the seed spread of the RMSE."""
    if "out_prd" not in cross.columns:
        return ""
    names = [("rmse_mv", "RMSE (mV)", 4), ("snr_db", "SNR (dB)", 2), ("ssd", "SSD (mV^2)", 2), ("mad", "MAD (mV)", 3), ("prd", "PRD (%)", 1), ("cos", "CosSim", 3), ("pcc", "PCC", 3)]
    out = ["# D. Standard denoising metrics (per record, seed-averaged; mean +- SD over records)", ""]
    for arm in sorted(cross["eval_arm"].unique()):
        sub = cross[cross["eval_arm"] == arm]
        ref = sub.drop_duplicates("ecg_id")
        rows = [["noisy input", "-", "-", *[f"{ref['in_' + c].mean():.{dg}f} +- {ref['in_' + c].std():.{dg}f}" for c, _, dg in names], "-", "-"]]
        for (label, train), g in sub.groupby(["label", "train_arm"]):
            per = g.groupby("ecg_id")[["out_" + c for c, _, _ in names]].mean()
            seed_means = g.groupby("checkpoint")["out_rmse_mv"].mean()
            spread = f"{seed_means.std():.4f}" if len(seed_means) > 1 else "-"
            imp = (per["out_snr_db"] - ref.set_index("ecg_id")["in_snr_db"].reindex(per.index)).mean()
            rows.append([str(label), str(train), str(len(seed_means)), *[f"{per['out_' + c].mean():.{dg}f} +- {per['out_' + c].std():.{dg}f}" for c, _, dg in names], f"{imp:+.2f}", spread])
        out += [f"### Evaluated on `{arm}` noise", "", md(rows, ["model", "trained on", "seeds", *[n for _, n, _ in names], "SNR improvement (dB)", "RMSE SD over seeds"]), ""]
    return "\n".join(out)


def confirmatory(cross: pd.DataFrame, real: pd.DataFrame, rng: np.random.Generator) -> str:
    """The hypotheses of docs/CONFIRMATORY_PLAN.md section 2 (H1-H3), seed-averaged, Holm within each family."""
    out = ["# C. Confirmatory table (docs/CONFIRMATORY_PLAN.md, H1-H3; H4 is in report_downstream.md)", ""]
    pc = pool_seeds(cross, [k for k in ("label", "train_arm", "eval_arm", "split", "ecg_id") if k in cross.columns])
    el = pc[(pc["train_arm"] == "electrode") & (pc["eval_arm"] == "electrode")]
    wide = el.pivot(index="ecg_id", columns="label", values="out_rmse_mv")
    rows: list[tuple[str, str, float, np.ndarray, float, str]] = []  # id, text, point, draws, null, direction
    for hid, a, b in (("H1a", "m2_rel", "m0"), ("H1b", "m2_rel", "unet12")):
        if a in wide and b in wide:
            w = wide[[a, b]].dropna()
            xa, xb = w[a].to_numpy(), w[b].to_numpy()
            p, d = boot_draws(np.mean, xa - xb, None, rng)
            wilcox = wilcoxon(xa, xb).pvalue
            rows.append((hid, f"mean per-record RMSE difference {a} - {b} in mV, electrode arm (ratio {xa.mean() / xb.mean():.3f}; "
                              f"Wilcoxon signed-rank p = {wilcox:.2g})", p, d, 0.0, "<"))
    pr = pool_seeds(real, ["label", "train_arm", "ecg_id"])
    rw = pr.pivot(index="ecg_id", columns="checkpoint", values="beat_residual_mv") if not pr.empty else pd.DataFrame()
    if "input" in rw:
        ratio = rw.div(rw["input"], axis=0)
        for hid, label, arm in (("H2a", "unet12", "electrode"), ("H2b", "cbam_dae", "electrode"), ("H2c", "unet12", "dipole")):
            a, b = f"{label}|{arm}|seed-mean", f"{label}|baseline|seed-mean"
            if a in ratio and b in ratio:
                d_ = (ratio[a] - ratio[b]).dropna().to_numpy()
                p, d = boot_draws(np.mean, d_, None, rng)
                rows.append((hid, f"beat-residual ratio, {label} {arm}-trained minus additive-trained", p, d, 0.0, "<" if hid != "H2c" else "est"))
    rel = pr[(pr["checkpoint"] != "input") & (pr["label"] == "m2_rel") & (pr["train_arm"] == "electrode") & pr["rel_I"].notna()]
    if not rel.empty and (rel["labels_resolved"] == 1).any():
        w_ = within_record_auroc(rel[rel["labels_resolved"] == 1])
        p, d = boot_draws(np.mean, w_, None, rng)
        rows.append(("H3", "within-record AUROC of the reliability output, m2_rel electrode", p, d, 0.5, ">"))
    families = {"H1a": 0, "H1b": 0, "H2a": 1, "H2b": 1}
    pvals = {}
    for hid, _t, _p, d, null, direction in rows:
        if direction == "<":
            pvals[hid] = (np.sum(d >= null) + 1) / (len(d) + 1)
        elif direction == ">":
            pvals[hid] = (np.sum(d <= null) + 1) / (len(d) + 1)
    decided: dict[str, bool] = {}
    for fam in (0, 1):
        ids = [h for h in pvals if families.get(h) == fam]
        for h, r in zip(ids, holm_reject([pvals[h] for h in ids])):
            decided[h] = r
    for h in pvals:
        decided.setdefault(h, pvals[h] <= 0.025)  # H3: single test
    table = []
    for hid, text, p, d, null, direction in rows:
        verdict = "estimation only" if direction == "est" else ("SUPPORTED" if decided[hid] else "not shown")
        table.append([hid, text, fmt(p, np.percentile(d, 2.5), np.percentile(d, 97.5), 5), f"{null}", verdict])
    out.append(md(table, ["id", "quantity", "estimate [95 % CI]", "null value", "verdict (Holm within family)"]))
    out.append("")
    return "\n".join(out)


def seed_of(name: str) -> str:
    """Seed tag of a checkpoint name such as m2_rel_electrode_u1_w128_conv_s2 (-> "s2"); "" if there is none."""
    tail = name.rsplit("_", 1)[-1]
    return tail if len(tail) > 1 and tail[0] == "s" and tail[1:].isdigit() else ""


def pool_seeds(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per (model label, training arm, record, ...): numeric columns averaged over the seeds of that model.

    The seed-averaged per-record error is the expected error of one training run on that record. The records stay the
    unit of the paired bootstrap, so the interval reflects record sampling; seed-to-seed spread is reported by the
    per-seed tables.
    """
    keep = df[df["checkpoint"] != "input"]
    num = [c for c in keep.columns if c not in keys + ["checkpoint"] and pd.api.types.is_numeric_dtype(keep[c])]
    other = [c for c in keep.columns if c not in keys + num + ["checkpoint"]]
    agg = {**{c: "mean" for c in num}, **{c: "first" for c in other}}
    out = keep.groupby(keys, as_index=False, sort=False).agg(agg)
    out["checkpoint"] = out["label"].astype(str) + "|" + out["train_arm"].astype(str) + "|seed-mean"
    return pd.concat([df[df["checkpoint"] == "input"], out], ignore_index=True)


def in_domain(cross: pd.DataFrame, rng: np.random.Generator) -> str:
    out = ["## 1. In-domain comparison on the arm each model was trained on (validation, per record)", ""]
    for arm in sorted(cross["train_arm"].unique()):
        sub = cross[(cross["train_arm"] == arm) & (cross["eval_arm"] == arm)]
        refs = sub[sub["label"] == "m0"]["checkpoint"].unique()
        if len(refs) == 0 or sub["checkpoint"].nunique() < 2:
            continue
        ref = refs[0]
        wide = sub.pivot(index="ecg_id", columns="checkpoint", values="out_rmse_mv").dropna()
        inp = sub[sub["checkpoint"] == ref].set_index("ecg_id").loc[wide.index]
        out.append(f"### Arm `{arm}`: reference R0 = `{ref}` ({len(wide)} records; input pooled RMSE {pooled(inp['in_rmse_mv'].to_numpy()):.4f} mV)")
        out.append("")
        rows = []
        for ck in wide.columns:
            x, r = wide[ck].to_numpy(), wide[ref].to_numpy()
            trimmed = x[x <= np.quantile(x, 0.95)].mean()
            if ck == ref:
                rows.append([ck, f"{pooled(x):.4f}", f"{x.mean():.4f}", f"{np.median(x):.4f}", f"{trimmed:.4f}", "-", "-", "-", "-"])
                continue
            pr = boot_ci(lambda a, b: np.sqrt((a ** 2).mean() / (b ** 2).mean()), x, r, rng)
            mr = boot_ci(lambda a, b: a.mean() / b.mean(), x, r, rng)
            dr = boot_ci(lambda a, b: np.median(a) / np.median(b), x, r, rng)
            rows.append([ck, f"{pooled(x):.4f}", f"{x.mean():.4f}", f"{np.median(x):.4f}", f"{trimmed:.4f}",
                         fmt(*pr), fmt(*mr), fmt(*dr), f"{np.mean(x < r):.2f}"])
        out.append(md(rows, ["checkpoint", "pooled RMSE", "mean per-record", "median per-record", "trimmed mean (95 %)",
                             "pooled ratio vs R0", "mean ratio vs R0", "median ratio vs R0", "win rate vs R0"]))
        out.append("")
        sev = inp["sev_mean"]
        quart = pd.qcut(sev, 4, labels=["Q1 mild", "Q2", "Q3", "Q4 severe"])
        qrows = []
        for ck in wide.columns:
            if ck == ref:
                continue
            row = [ck]
            for q in quart.cat.categories:
                idx = (quart == q).to_numpy()
                row.append(fmt(*boot_ci(lambda a, b: np.sqrt((a ** 2).mean() / (b ** 2).mean()), wide[ck].to_numpy()[idx], wide[ref].to_numpy()[idx], rng, 1000), 2))
            qrows.append(row)
        out.append("Pooled-RMSE ratio vs R0 by severity quartile (< 1 = better than R0):")
        out.append("")
        out.append(md(qrows, ["checkpoint", *quart.cat.categories]))
        out.append("")
    return "\n".join(out)


def real_noise(real: pd.DataFrame, rng: np.random.Generator) -> str:
    out = ["## 2. Real noise (realnoise_dev), per record", ""]
    wide = {c: real.pivot(index="ecg_id", columns="checkpoint", values=c) for c in ("beat_residual_mv", "lead_consistency_mv", "qrs_amp_ratio")}
    meta = real[real["checkpoint"] != "input"].drop_duplicates("checkpoint").set_index("checkpoint")[["label", "train_arm"]]
    ratio = wide["beat_residual_mv"].div(wide["beat_residual_mv"]["input"], axis=0)
    rows = []
    for ck in meta.index:
        d = ratio[ck].dropna().to_numpy()
        p, lo, hi = boot_ci(np.mean, d, None, rng)
        lc, qa = wide["lead_consistency_mv"][ck], wide["qrs_amp_ratio"][ck]
        rows.append([ck, str(meta.loc[ck, "train_arm"]), fmt(p, lo, hi, 4), f"{lc.median():.5f}", f"{qa.median():.4f}", f"{qa.quantile(0.05):.4f}"])
    inp_lc = wide["lead_consistency_mv"]["input"].median()
    out.append(f"Beat residual relative to the device-filtered input (< 1 = beat-to-beat noise removed; mean of per-record ratios, 95 % CI); lead consistency median (input: {inp_lc:.5f} mV); QRS amplitude kept (median, 5th percentile):")
    out.append("")
    out.append(md(rows, ["checkpoint", "trained on", "beat residual ratio", "lead consistency (mV)", "QRS amp kept (median)", "QRS amp kept (p5)"]))
    out.append("")
    prow = []
    for label in sorted(meta["label"].unique()):
        add = meta[(meta["label"] == label) & (meta["train_arm"] == "baseline")].index
        if len(add) == 0:
            continue
        for ck in meta[(meta["label"] == label) & (meta["train_arm"] != "baseline")].index:
            d = (ratio[ck] - ratio[add[0]]).dropna().to_numpy()
            prow.append([f"{label}: {meta.loc[ck, 'train_arm']} - additive", fmt(*boot_ci(np.mean, d, None, rng), 4)])
    for a_label, b_label in (("m2_rel", "m0"), ("m2_rel", "unet12"), ("m0", "unet12")):
        for arm in sorted(meta["train_arm"].unique()):
            a = meta[(meta["label"] == a_label) & (meta["train_arm"] == arm)].index
            b = meta[(meta["label"] == b_label) & (meta["train_arm"] == arm)].index
            if len(a) and len(b):
                d = (ratio[a[0]] - ratio[b[0]]).dropna().to_numpy()
                prow.append([f"{arm}: {a_label} - {b_label}", fmt(*boot_ci(np.mean, d, None, rng), 4)])
    out.append("Paired differences in the beat-residual ratio (negative = the first removes more real noise):")
    out.append("")
    out.append(md(prow, ["comparison", "mean difference [95 % CI]"]))
    out.append("")
    rel = real[(real["checkpoint"] != "input") & real["rel_I"].notna() & (real["labels_resolved"] == 1)]
    out.append("## 3. Reliability output vs PTB-XL per-lead noise annotations")
    out.append("")
    if rel.empty:
        out.append("No model with a reliability output in this file.")
    for ck, g in rel.groupby("checkpoint"):
        scores = np.concatenate([g[f"rel_{l}"].to_numpy() for l in LEADS])
        labels = np.concatenate([g[f"noisy_{l}"].to_numpy() for l in LEADS])
        per_lead = {l: auroc(g[f"rel_{l}"].to_numpy(), g[f"noisy_{l}"].to_numpy()) for l in LEADS}
        within = []
        mat_s = np.stack([g[f"rel_{l}"].to_numpy() for l in LEADS], axis=1)
        mat_y = np.stack([g[f"noisy_{l}"].to_numpy() for l in LEADS], axis=1)
        for s, y in zip(mat_s, mat_y):
            if 0 < y.sum() < len(LEADS):
                within.append(auroc(s, y))
        w_arr = np.array(within)
        w_p, w_lo, w_hi = boot_ci(np.mean, w_arr, None, rng)
        out.append(f"`{ck}`: pooled AUROC {auroc(scores, labels):.3f} ({len(labels)} lead readings, {int(labels.sum())} annotated noisy); "
                   f"**within-record** AUROC {fmt(w_p, w_lo, w_hi)} ({len(w_arr)} records with both noisy and clean leads).")
        out.append("")
        out.append(md([[l, f"{per_lead[l]:.3f}"] for l in LEADS], ["lead", "AUROC"]))
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cross", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cross, real = pd.read_csv(args.cross), pd.read_csv(args.real)
    cross["seed"], real["seed"] = cross["checkpoint"].map(seed_of), real["checkpoint"].map(seed_of)
    parts = ["# Extra analyses (exploratory, see script header)", ""]
    seeds = sorted(s for s in cross["seed"].unique() if s)
    if len(seeds) > 1:
        parts += [f"# A. Seed-averaged ({', '.join(seeds)}): per-record error averaged over the seeds of each model", "",
                  in_domain(pool_seeds(cross, ["label", "train_arm", "eval_arm", "split", "ecg_id"]), rng),
                  real_noise(pool_seeds(real, ["label", "train_arm", "ecg_id"]), rng)]
        for s in seeds:
            parts += [f"# B. Seed {s} only", "", in_domain(cross[cross["seed"] == s], rng),
                      real_noise(real[(real["seed"] == s) | (real["checkpoint"] == "input")], rng)]
    else:
        parts += [in_domain(cross, rng), real_noise(real, rng)]
    parts.append(confirmatory(cross, real, rng))
    parts.append(standard_table(cross))
    Path(args.out).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
