"""Paper tables from the locked test results (markdown, paper/tables.md). Nothing typed in by hand.

Table I   standard denoising metrics, electrode test noise, mean +- SD over records (seeds averaged per record first)
Table II  standard metrics, additive test noise (same models)
Table III real noise (realnoise_test): medians of the reference-free metrics, per model and training noise
Table IV  downstream classifier, macro AUROC per condition (from report_downstream.md, copied verbatim)

  python scripts/paper/make_tables.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DS = Path(__file__).resolve().parents[3]
TEST = DS / "kaggle_results" / "kaggle_eval_test" / "eval"
OUT = DS / "paper" / "tables.md"
NAMES = {"m2_rel": "R3 (proposed)", "m1_rel": "R2", "m0_rel": "R1", "m0": "R0", "unet12": "U-Net", "cbam_dae": "CBAM-DAE"}
ARM = {"baseline": "additive", "dipole": "dipole", "electrode": "electrode", "mixed": "mixed"}
STD = [("rmse_mv", "RMSE (µV)", 1000), ("snr_db", "SNR (dB)", 1), ("ssd", "SSD", 1), ("mad", "MAD (mV)", 1),
       ("prd", "PRD (%)", 1), ("cos", "Cosine", 1), ("pcc", "PCC", 1)]


def std_table(cross: pd.DataFrame, arm: str) -> list[str]:
    d = cross[cross.eval_arm == arm].copy()
    d = d.rename(columns={"out_rmse_mv": "out_rmse_mv", "in_rmse_mv": "in_rmse_mv"})
    cols = ["out_rmse_mv"] + [f"out_{k}" for k, _, _ in STD[1:]]
    per = d.groupby(["label", "train_arm", "ecg_id"])[cols].mean().reset_index()
    inp = d.groupby("ecg_id")[["in_rmse_mv"] + [f"in_{k}" for k, _, _ in STD[1:]]].first()
    lines = [f"| Model | Training noise | " + " | ".join(h for _, h, _ in STD) + " |", "|---|---|" + "---|" * len(STD)]
    row = "| Noisy input | - | " + " | ".join(
        f"{inp[('in_rmse_mv' if k == 'rmse_mv' else f'in_{k}')].mean() * s:.3g} ± {inp[('in_rmse_mv' if k == 'rmse_mv' else f'in_{k}')].std() * s:.2g}"
        for k, _, s in STD) + " |"
    lines.append(row)
    order = ["cbam_dae", "unet12", "m0", "m0_rel", "m1_rel", "m2_rel"]
    for lab in order:
        for tr in ["baseline", "dipole", "electrode", "mixed"]:
            g = per[(per.label == lab) & (per.train_arm == tr)]
            if g.empty:
                continue
            cells = []
            for k, _, s in STD:
                c = "out_rmse_mv" if k == "rmse_mv" else f"out_{k}"
                cells.append(f"{g[c].mean() * s:.3g} ± {g[c].std() * s:.2g}")
            lines.append(f"| {NAMES[lab]} | {ARM[tr]} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    cross = pd.read_csv(TEST / "cross_test.csv")
    lines = ["# Paper tables (generated from kaggle_results/kaggle_eval_test; test split, run once)", "",
             "## Table I. Electrode-artifact test noise (1,652 records): mean ± SD over records; seeds averaged per record", ""]
    lines += std_table(cross, "electrode")
    lines += ["", "## Table II. Additive test noise (NSTDB), same models", ""]
    lines += std_table(cross, "baseline")
    real = pd.read_csv(TEST / "real_test.csv")
    lines += ["", "## Table III. Real noise (realnoise_test, 517 records): medians over records; seeds averaged per record", "",
              "| Model | Training noise | lead consistency (µV) | beat residual / input | QRS amplitude kept |", "|---|---|---|---|---|"]
    inp = real[real.checkpoint == "input"]
    lines.append(f"| Noisy input | - | {inp.lead_consistency_mv.median() * 1000:.2f} | 1.000 | 1.000 |")
    base = inp.set_index("ecg_id").beat_residual_mv
    for lab in ["cbam_dae", "unet12", "m0", "m0_rel", "m1_rel", "m2_rel"]:
        for tr in ["baseline", "dipole", "electrode", "mixed"]:
            g = real[(real.label == lab) & (real.train_arm == tr)]
            if g.empty:
                continue
            p = g.groupby("ecg_id")[["lead_consistency_mv", "beat_residual_mv", "qrs_amp_ratio"]].mean()
            ratio = (p.beat_residual_mv / base.reindex(p.index)).median()
            lines.append(f"| {NAMES[lab]} | {ARM[tr]} | {p.lead_consistency_mv.median() * 1000:.2f} | {ratio:.3f} | {p.qrs_amp_ratio.median():.3f} |")
    rep = (TEST / "report_downstream.md").read_text(encoding="utf-8")
    lines += ["", "## Table IV. Downstream classifier (copied from report_downstream.md)", "", rep]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
