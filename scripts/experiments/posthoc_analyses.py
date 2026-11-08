"""Post-hoc analyses run after the confirmatory test.
All run AFTER the confirmatory test; they are reported as post hoc. Models and data are unchanged; nothing is selected.

  A  synthetic test (electrode and additive arms, exact test conditions: batch 8, base seed 42): for R3 seed 0, per record and lead,
     predicted lead corruption, true lead severity, output and input RMSE; predicted vs true electrode severity; intervals of the
     clean, noisy and R3 signals (lead II, DWT delineator as in the main evaluation, and the median-beat delineator).
     -> calibration (reliability diagram, Spearman, ECE), risk-coverage, interval degradation by severity octile, IEC tolerances.
  B  electrode case series: the 28 PTB-XL records annotated 'electrodes_problems' (real input): R3's lead and electrode corruption,
     against the technician's text.
  C  IEC 60601-2-25 interval tolerances on realnoise_test (models vs GE 12SL), from real_test.csv.
  D  minimum detectable effect of the H2 comparison on realnoise_test.

Outputs: ../paper/posthoc/ (csv per part, report.md). Part A is checkpointed per batch (restart continues).

  python scripts/experiments/posthoc_analyses.py [--parts A B C D]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "digitization" / "scripts"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.experiment.baff_batching import iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.device import apply_determinism  # noqa: E402
from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

DS = _ROOT.parent
OUT = DS / "paper" / "posthoc"
CK = _ROOT / "digitization" / "private" / "bd_ckpt" / "runs" / "m2_rel_electrode_u1_w128_conv_s0" / "best_model.pt"
TEST = DS / "kaggle_results" / "kaggle_eval_test" / "eval"
SL12 = DS / "kaggle_results" / "kaggle_eval_test" / "ptb-xl-plus" / "features" / "12sl_features.csv"
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
ELECTRODES = ("RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6")
# IEC 60601-2-25:2011 201.12.4.4.2 (CSE-based global interval accuracy): |mean difference| and SD limits, ms
IEC = {"pr_ms": (10, 10), "qrs_ms": (6, 10), "qt_ms": (25, 30)}


def intervals(x: np.ndarray) -> dict:
    from delineator_check import median_beat_slope
    from thesis_pipeline.evaluation.real_noise_metrics import lead_ii_intervals_ms

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q, t, p = lead_ii_intervals_ms(x, 500.0)
        out.update(dwt_qrs=q, dwt_qt=t, dwt_pr=p)
        q, t, p = median_beat_slope(x[:, 1].astype(float))
        out.update(mb_qrs=q, mb_qt=t, mb_pr=p)
    return out


def part_a(arm: str) -> None:
    cfg, paths = load_config()
    dev = torch.device("cpu")
    trainer, _ = build_trainer_from_checkpoint(CK, noise_pools_dir=paths.noise_pools_dir, device=dev)
    graph, head = trainer.runtime_graph, trainer.model
    head.eval()
    df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, "test")
    rec_path, lead_path = OUT / f"A_{arm}_records.csv", OUT / f"A_{arm}_leads.csv"
    done = set(pd.read_csv(rec_path).ecg_id) if rec_path.exists() else set()
    t0 = time.perf_counter()
    with torch.no_grad():
        for bi, batch in enumerate(iter_ordered_batches(df, split_name="test", ptbxl_root=paths.ptbxl_root, fs=500, batch_size=8,
                                                        base_seed=42, mode=arm, stage2_config=stage2_config_for(cfg, arm))):
            ids = [int(i) for i in batch["ecg_ids"]]
            if all(i in done for i in ids):
                continue
            clean_mv, _s2, clean_norm, stage3, med, scale, gt = graph._stage2_stage3(
                clean=batch["clean_ecg"].float(), mode=arm, seed=batch_seed(batch), stage2_config=batch.get("stage2_config"),
                noise_split=str(batch["noise_split"]), return_gt=True)
            bs = batch_seed(batch)
            torch.manual_seed(int(bs[0]) if isinstance(bs, list) else int(bs))
            s4, _s5, _lat, recon = graph._stages_4_to_6(stage3, head, clean_norm)
            out = (recon["reconstructed_tensor"] * scale + med).numpy()
            noisy = (stage3 * scale + med).numpy()
            clean = clean_mv.numpy()
            rel_l = s4.reliability_lead.numpy()  # (B, T, 12): predicted corruption
            rel_e = None if s4.reliability_electrode is None else s4.reliability_electrode.numpy()
            sev_l = torch.as_tensor(gt["lead"]).float().numpy()
            sev_e = torch.as_tensor(gt["electrode"]).float().numpy() if "electrode" in gt else None
            recs, leads = [], []
            for j, i in enumerate(ids):
                r = {"ecg_id": i, "arm": arm, "sev_mean": float(sev_l[j].mean())}
                for tag, sig in (("clean", clean[j]), ("noisy", noisy[j]), ("r3", out[j])):
                    for k, v in intervals(sig).items():
                        r[f"{tag}_{k}"] = v
                if rel_e is not None and sev_e is not None:
                    for e, nm in enumerate(ELECTRODES):
                        r[f"pred_e_{nm}"] = float(rel_e[j, :, e].mean())
                        r[f"true_e_{nm}"] = float(sev_e[j, :, e].mean())
                recs.append(r)
                for k, ld in enumerate(LEADS):
                    leads.append({"ecg_id": i, "arm": arm, "lead": ld, "pred": float(rel_l[j, :, k].mean()), "true": float(sev_l[j, :, k].mean()),
                                  "out_rmse": float(np.sqrt(((out[j, :, k] - clean[j, :, k]) ** 2).mean())),
                                  "in_rmse": float(np.sqrt(((noisy[j, :, k] - clean[j, :, k]) ** 2).mean()))})
            pd.DataFrame(recs).to_csv(rec_path, mode="a", header=not rec_path.exists(), index=False)
            pd.DataFrame(leads).to_csv(lead_path, mode="a", header=not lead_path.exists(), index=False)
            done.update(ids)
            if bi % 10 == 0:
                print(f"A {arm} batch {bi} records {len(done)} {time.perf_counter() - t0:.0f}s", flush=True)


def part_b() -> None:
    cfg, paths = load_config()
    dev = torch.device("cpu")
    trainer, _ = build_trainer_from_checkpoint(CK, noise_pools_dir=paths.noise_pools_dir, device=dev)
    graph, head = trainer.runtime_graph, trainer.model
    head.eval()
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    df = select_split_metadata(meta, paths.splits_dir, "electrode_problems_case_series")
    rows = []
    with torch.no_grad():
        for batch in iter_ordered_batches(df, split_name="electrode_problems_case_series", ptbxl_root=paths.ptbxl_root, fs=500,
                                          batch_size=4, base_seed=0, mode="baseline", stage2_config=None):
            _obs, stage3, _med, _scale = graph.prepare_real_input(batch["clean_ecg"].float(), apply_filter=True)
            torch.manual_seed(0)
            s4, *_ = graph._stages_4_to_6(stage3, head, None)
            rl = s4.reliability_lead.numpy()
            re = None if s4.reliability_electrode is None else s4.reliability_electrode.numpy()
            for j, i in enumerate(batch["ecg_ids"]):
                r = {"ecg_id": int(i), "annotation": str(meta.loc[int(i), "electrodes_problems"])}
                r.update({f"lead_{ld}": round(float(rl[j, :, k].mean()), 3) for k, ld in enumerate(LEADS)})
                if re is not None:
                    r.update({f"elec_{e}": round(float(re[j, :, k].mean()), 3) for k, e in enumerate(ELECTRODES)})
                    r["top_electrode"] = ELECTRODES[int(np.argmax(re[j].mean(0)))]
                r["top_lead"] = LEADS[int(np.argmax(rl[j].mean(0)))]
                rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "B_case_series.csv", index=False)
    print("B done", len(rows), flush=True)


def part_c() -> None:
    real = pd.read_csv(TEST / "real_test.csv", usecols=["checkpoint", "ecg_id", "qrs_ms", "qt_ms", "pr_ms"])
    sl = pd.read_csv(SL12, index_col="ecg_id")[["QRS_Dur_Global", "QT_Int_Global", "PR_Int_Global"]]
    sl.columns = ["qrs_ms", "qt_ms", "pr_ms"]
    rows = []
    for ck, g in real.groupby("checkpoint"):
        g = g.set_index("ecg_id")
        for m, (mlim, slim) in IEC.items():
            d = (g[m] - sl.reindex(g.index)[m]).dropna()
            rows.append({"checkpoint": ck, "interval": m, "n": len(d), "mean_diff": round(d.mean(), 1), "sd": round(d.std(ddof=1), 1),
                         "iec_mean_limit": mlim, "iec_sd_limit": slim, "pass": bool(abs(d.mean()) <= mlim and d.std(ddof=1) <= slim)})
    pd.DataFrame(rows).to_csv(OUT / "C_iec_realnoise.csv", index=False)
    print("C done", flush=True)


def part_d() -> None:
    real = pd.read_csv(TEST / "real_test.csv", usecols=["checkpoint", "ecg_id", "beat_residual_mv"])
    inp = real[real.checkpoint == "input"].set_index("ecg_id").beat_residual_mv
    res = {}
    for a, b, name in (("unet12_electrode_conv_s0", "unet12_baseline_conv_s0", "H2a U-Net s0"),
                       ("cbam_dae_electrode_conv_s0", "cbam_dae_baseline_conv_s0", "H2b CBAM-DAE")):
        ra = real[real.checkpoint == a].set_index("ecg_id").beat_residual_mv / inp
        rb = real[real.checkpoint == b].set_index("ecg_id").beat_residual_mv / inp
        d = (ra - rb).dropna()
        sd = float(d.std(ddof=1))
        res[name] = {"n": len(d), "sd_of_paired_difference": round(sd, 4), "mde_alpha05_power80": round(2.8016 * sd / np.sqrt(len(d)), 4),
                     "observed_mean_difference": round(float(d.mean()), 4)}
    (OUT / "D_mde.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("D done", res, flush=True)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def report() -> None:
    lines = ["# Post-hoc analyses (run after the confirmatory test; reported as post hoc)", ""]
    for arm in ("electrode", "baseline"):
        lp, rp = OUT / f"A_{arm}_leads.csv", OUT / f"A_{arm}_records.csv"
        if not lp.exists():
            continue
        L, Rr = pd.read_csv(lp), pd.read_csv(rp)
        rho = spearmanr(L.pred, L.true).statistic
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(L.pred, bins) - 1, 0, 9)
        ece = sum(abs(L.pred[idx == b].mean() - L.true[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())
        lines += [f"## A. {arm} test noise, R3 seed 0 ({L.ecg_id.nunique()} records, {len(L)} record-leads)", "",
                  f"Calibration of the lead corruption output against the simulator's true lead severity: Spearman {rho:.3f}; "
                  f"expected calibration error (10 bins) {ece:.3f}.", "",
                  "Risk-coverage (keep the record-leads the model trusts most; error of the reconstruction on those kept):", "",
                  "| coverage | mean output RMSE (mV) of kept leads | mean input RMSE of kept leads |", "|---|---|---|"]
        order = L.sort_values("pred")
        for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
            k = order.iloc[: int(cov * len(order))]
            lines.append(f"| {cov:.0%} | {k.out_rmse.mean():.4f} | {k.in_rmse.mean():.4f} |")
        oracle = L.sort_values("true").iloc[: int(0.8 * len(L))].out_rmse.mean()
        rand = L.sample(frac=0.8, random_state=0).out_rmse.mean()
        lines += ["", f"At 80 % coverage: random selection {rand:.4f}, oracle (true severity) {oracle:.4f}.", ""]
        if any(c.startswith("pred_e_") for c in Rr.columns):
            pe = Rr[[c for c in Rr.columns if c.startswith("pred_e_")]].to_numpy().ravel()
            te = Rr[[c for c in Rr.columns if c.startswith("true_e_")]].to_numpy().ravel()
            lines += [f"Electrode level: Spearman of predicted vs true electrode severity {spearmanr(pe, te).statistic:.3f} "
                      f"({len(pe)} record-electrodes).", ""]
        lines += ["Interval error vs the clean signal's own intervals, lead II, by severity octile (median absolute error, ms):", "",
                  "| octile | severity | noisy DWT QRS / QT / PR | R3 DWT QRS / QT / PR | noisy median-beat QRS / QT / PR | R3 median-beat QRS / QT / PR |",
                  "|---|---|---|---|---|---|"]
        q = pd.qcut(Rr.sev_mean, 8, labels=False, duplicates="drop")
        for o in sorted(q.dropna().unique()):
            g = Rr[q == o]
            cell = lambda tag, dl: " / ".join(f"{(g[f'{tag}_{dl}_{m}'] - g[f'clean_{dl}_{m}']).abs().median():.0f}" for m in ("qrs", "qt", "pr"))  # noqa: E731
            lines.append(f"| {int(o) + 1} | {g.sev_mean.median():.3f} | {cell('noisy', 'dwt')} | {cell('r3', 'dwt')} | {cell('noisy', 'mb')} | {cell('r3', 'mb')} |")
        lines += ["", "IEC 60601-2-25 check against the clean signal (median-beat delineator; |mean| / SD limits QRS 6/10, QT 25/30, PR 10/10 ms):", "",
                  "| signal | QRS mean, SD | QT mean, SD | PR mean, SD |", "|---|---|---|---|"]
        for tag in ("noisy", "r3"):
            parts = []
            for m in ("qrs", "qt", "pr"):
                d = (Rr[f"{tag}_mb_{m}"] - Rr[f"clean_mb_{m}"]).dropna()
                lim = IEC[f"{m}_ms"]
                parts.append(f"{d.mean():+.1f}, {d.std():.1f} {'pass' if abs(d.mean()) <= lim[0] and d.std() <= lim[1] else 'fail'}")
            lines.append(f"| {tag} | " + " | ".join(parts) + " |")
        lines.append("")
    if (OUT / "B_case_series.csv").exists():
        b = pd.read_csv(OUT / "B_case_series.csv")
        lines += ["## B. Electrode-problem case series (28 PTB-XL records, real input)", "",
                  md(b[["ecg_id", "annotation", "top_lead"] + (["top_electrode"] if "top_electrode" in b else [])]), ""]
    if (OUT / "C_iec_realnoise.csv").exists():
        c = pd.read_csv(OUT / "C_iec_realnoise.csv")
        lines += ["## C. IEC 60601-2-25 on realnoise_test, lead II delineation vs GE 12SL global values", "",
                  "Note: single-lead delineation vs a 12-lead global algorithm; the input row shows the floor of this comparison.", "",
                  md(c), ""]
    if (OUT / "D_mde.json").exists():
        lines += ["## D. Minimum detectable effect (H2, paired, alpha 0.05 two-sided, power 0.80)", "", "```", (OUT / "D_mde.json").read_text(), "```"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["D", "C", "B", "A"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    apply_determinism(seed=42, deterministic_algorithms=True)
    torch.set_num_threads(2)
    for p in args.parts:
        if p == "A":
            part_a("electrode")
            part_a("baseline")
        elif p == "B":
            part_b()
        elif p == "C":
            part_c()
        elif p == "D":
            part_d()
        report()


if __name__ == "__main__":
    main()
