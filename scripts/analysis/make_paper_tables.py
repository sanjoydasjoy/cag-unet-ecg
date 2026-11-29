"""Recompute the result tables of the paper from the per-record files in results/.

Writes one CSV per table to outputs/tables/:
  metrics.csv      reconstruction metrics on electrode-level test noise (mean and SD over records)
  cross_noise.csv  mean output RMSE / mean input RMSE for every training noise x test noise pair
  ladder.csv       mean per-record RMSE of the four U-Net variants for each seed
  real_noise.csv   medians of the reference-free measures on the real noisy test records
  components.csv   simulator ablation: simulated RMSE and real-noise beat residual ratio against the full simulator
  external.csv     macro AUROC on the external paper-ECG cohort

Models with several seeds are averaged per record first. The hypothesis tests are reported by analyze_extra.py (H1-H3) and
analyze_downstream.py (H4).

  python scripts/analysis/make_paper_tables.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"input": "Noisy input", "m2_rel": "CAG-UNet", "m1_rel": "Concat-conditioned U-Net", "m0_rel": "Multi-task U-Net",
         "m0": "Base U-Net", "unet12": "U-Net", "cbam_dae": "CBAM-DAE"}
NOISE = {"baseline": "additive", "dipole": "dipole", "electrode": "electrode", "mixed": "mixed", "-": "-"}
METRICS = {"rmse_uv": "rmse_mv", "snr_db": "snr_db", "ssd": "ssd", "mad_mv": "mad", "prd_pct": "prd", "cosine": "cos", "pcc": "pcc"}
LADDER = ("m0", "m0_rel", "m1_rel", "m2_rel")
ABLATIONS = {"nocoupling": ("Without inter-electrode coupling", "continue_nocoupling"),
             "nopowerline": ("Without powerline", "components_1"),
             "nowct": ("Without WCT propagation", "components_2"),
             "noleadoff": ("Without lead-off", "components_2")}
N_BOOT = 2000


def load(results: Path, kind: str) -> pd.DataFrame:
    """Test-run rows plus the additional seeds of the two intermediate U-Net variants (kind: cross or real)."""
    main = pd.read_csv(results / "test" / f"{kind}_test.csv.gz")
    extra = [pd.read_csv(results / "ladder" / f"ladder_s{s}_{kind}_test.csv.gz") for s in (1, 2)]
    extra = [e[e.label != "input"] for e in extra]
    return pd.concat([main, *[e[main.columns] for e in extra]], ignore_index=True)


def metrics_table(cross: pd.DataFrame) -> pd.DataFrame:
    d = cross[cross.eval_arm == "electrode"]
    groups = [("input", "-", d.drop_duplicates("ecg_id"), "in_")]
    groups += [(label, train, g, "out_") for (label, train), g in d.groupby(["label", "train_arm"])]
    rows = []
    for label, train, g, prefix in groups:
        per = g.groupby("ecg_id")[[prefix + c for c in METRICS.values()]].mean()
        row = {"model": NAMES[label], "training_noise": NOISE[train], "records": len(per)}
        for name, column in METRICS.items():
            scale = 1000.0 if name == "rmse_uv" else 1.0
            row[f"{name}_mean"] = scale * per[prefix + column].mean()
            row[f"{name}_sd"] = scale * per[prefix + column].std()
        rows.append(row)
    return pd.DataFrame(rows)


def cross_noise_table(cross: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, train, test), g in cross.groupby(["label", "train_arm", "eval_arm"]):
        per = g.groupby("ecg_id")[["out_rmse_mv", "in_rmse_mv"]].mean()
        rows.append({"model": NAMES[label], "training_noise": NOISE[train], "test_noise": NOISE[test],
                     "rmse_ratio": per.out_rmse_mv.mean() / per.in_rmse_mv.mean()})
    return pd.DataFrame(rows)


def ladder_table(cross: pd.DataFrame) -> pd.DataFrame:
    d = cross[(cross.train_arm == "electrode") & (cross.eval_arm == "electrode") & cross.label.isin(LADDER)]
    d = d.assign(seed=d.checkpoint.str.extract(r"_s(\d)$")[0].astype(int))
    table = d.groupby(["label", "seed"]).out_rmse_mv.mean().mul(1000).unstack().loc[list(LADDER)]
    table.columns = [f"seed_{s}_uv" for s in table.columns]
    table["mean_uv"] = table.mean(axis=1)
    return table.rename(index=NAMES).rename_axis("model").reset_index()


def real_noise_table(real: pd.DataFrame) -> pd.DataFrame:
    columns = ["lead_consistency_mv", "beat_residual_mv", "qrs_amp_ratio"]
    inp = real[real.checkpoint == "input"].drop_duplicates("ecg_id").set_index("ecg_id")
    rows = []
    for (label, train), g in real.groupby(["label", "train_arm"]):
        per = inp[columns] if label == "input" else g.groupby("ecg_id")[columns].mean()
        ratio = per.beat_residual_mv / inp.beat_residual_mv.reindex(per.index)
        rows.append({"model": NAMES[label], "training_noise": NOISE[train], "records": len(per),
                     "lead_consistency_uv": 1000 * per.lead_consistency_mv.median(),
                     "beat_residual_ratio": ratio.median(), "qrs_amplitude_ratio": per.qrs_amp_ratio.median()})
    return pd.DataFrame(rows)


def components_table(results: Path, cross: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """U-Net, seed 0: each simulator component removed in turn (mean over records, paired bootstrap over records)."""
    inp = real[real.checkpoint == "input"].drop_duplicates("ecg_id").set_index("ecg_id").beat_residual_mv

    def measures(c: pd.DataFrame, r: pd.DataFrame, checkpoint: str) -> tuple[float, pd.Series]:
        sim = c[(c.checkpoint == checkpoint) & (c.eval_arm == "electrode")].out_rmse_mv.mean() * 1000
        beat = r[r.checkpoint == checkpoint].set_index("ecg_id").beat_residual_mv
        return sim, beat / inp.reindex(beat.index)

    full_sim, full = measures(cross, real, "unet12_electrode_conv_s0")
    rows = [{"training_noise": "Full electrode-level simulator", "simulated_rmse_uv": full_sim, "beat_residual_ratio": full.mean()}]
    rng = np.random.default_rng(0)
    variants = []
    for key, (name, stem) in ABLATIONS.items():
        c = pd.read_csv(results / "ablation_components" / f"{stem}_cross_test.csv.gz")
        r = pd.read_csv(results / "ablation_components" / f"{stem}_real_test.csv.gz")
        variants.append((name, measures(c, r, f"unet12_electrode-{key}_abl_s0")))
    variants.append(("Additive training (reference)", measures(cross, real, "unet12_baseline_conv_s0")))
    for name, (sim, ratio) in variants:
        diff = (ratio - full).dropna().to_numpy()
        boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({"training_noise": name, "simulated_rmse_uv": sim, "beat_residual_ratio": ratio.mean(),
                     "difference_to_full": diff.mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def external_table(results: Path) -> pd.DataFrame:
    rows = []
    for layout, name, classifier in (("GE", "bd_ge_test", "plain GE-layout"), ("GE", "bd_ge_test_robust", "digitization-robust GE-layout")):
        report = json.loads((results / "external" / f"{name}.json").read_text(encoding="utf-8"))
        for stratum in ("all", "usable"):
            s = report[stratum]
            rows.append({"layout": layout, "classifier": classifier, "sheets": stratum, "n": s["n"], "classes": len(s["classes"]),
                         "macro_auroc": s["macro_auroc"]})
    for name, classifier in (("bd_end_to_end_n116", "frozen 10-s"), ("bd_end_to_end_robust_n116", "digitization-robust 10-s"),
                             ("bd_end_to_end_final_n116", "lead-quality-aware")):
        report = json.loads((results / "external" / f"{name}.json").read_text(encoding="utf-8"))
        s = report["strata"]["all"]
        rows.append({"layout": "SE-12", "classifier": classifier, "sheets": "all", "n": s["n"],
                     "classes": len(report["scored_classes"]), "macro_auroc": s["input"]["macro_auroc"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables")
    args = ap.parse_args()
    cross, real = load(args.results, "cross"), load(args.results, "real")
    tables = {"metrics": metrics_table(cross), "cross_noise": cross_noise_table(cross), "ladder": ladder_table(cross),
              "real_noise": real_noise_table(real), "components": components_table(args.results, cross, real),
              "external": external_table(args.results)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.4f}')}")


if __name__ == "__main__":
    main()
