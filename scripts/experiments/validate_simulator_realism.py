"""Realism of the corruption arms vs real noisy PTB-XL records (WORK_PLAN 3.9).

Real set:      realnoise_test (fold-10 records with noise annotations, no pacemaker).
Synthetic set: clean_test records corrupted by each arm (NSTDB *test* noise segment), severity-matched to the real set.
Arms:          additive (NSTDB), dipole, electrode_additive (electrode physics without lead-off/reversal), electrode_full.
Outputs (outputs/realism/<timestamp>/): realism_summary.json, realism_features.csv, psd.png, correlation.png.

Usage (from ecg_thesis/):  python scripts/experiments/validate_simulator_realism.py [--n-synth-pool 1200]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.realism import (  # noqa: E402
    FEATURE_NAMES,
    beat_residual,
    discriminator_auc,
    ks_distance,
    mean_correlation_matrix,
    mean_psd,
    residual_features,
    severity_match,
)
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import apply_stage2  # noqa: E402

ARMS = ("additive", "dipole", "electrode_additive", "electrode_full")


def _arm_config(arm: str, cfg: dict, rng: np.random.Generator, snr_range: tuple[float, float]) -> tuple[str, dict]:
    """Stage-2 mode and a config with the severity widened to the requested total-SNR range."""
    if arm == "additive":
        c = copy.deepcopy(cfg["corruption"]["baseline"])
        shift = float(rng.uniform(*snr_range))
        for key in ("bw", "ma", "em"):
            lo, hi = c[key]["snr"]
            c[key]["snr"] = [lo + shift, hi + shift]
        return "baseline", c
    if arm == "dipole":
        c = copy.deepcopy(cfg["corruption"]["dipole"])
    else:
        c = copy.deepcopy(cfg["corruption"]["electrode"])
        if arm == "electrode_additive":
            c["lead_off"] = {"enabled": False}
            c["reversal"] = {"enabled": False}
    c["snr_calibration"] = None
    c["snr_db_range"] = list(snr_range)
    return ("dipole" if arm == "dipole" else "electrode"), c


def _collect(frame: pd.DataFrame, paths, fs: int, transform=None, max_n: int | None = None):
    residuals, rows = [], []
    for k, (ecg_id, row) in enumerate(frame.iterrows()):
        if max_n is not None and len(residuals) >= max_n:
            break
        ecg, _ = read_clean_ecg_time_lead(record_path(row, paths.ptbxl_root, fs), expected_fs=fs)
        if transform is not None:
            ecg = transform(k, int(ecg_id), ecg)
        res = beat_residual(ecg, float(fs))
        if res is None:
            continue
        feats = residual_features(res, float(fs))
        feats["ecg_id"] = int(ecg_id)
        residuals.append(res.residual)
        rows.append(feats)
    return residuals, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--n-synth-pool", type=int, default=1200)
    ap.add_argument("--max-real", type=int, default=0, help="0 = all realnoise_test records")
    ap.add_argument("--synthetic-snr-range", type=float, nargs=2, default=(0.0, 30.0))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=str, default=None)
    args = ap.parse_args()

    cfg, paths = load_config()
    fs = int(args.fs)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    real_frame = select_split_metadata(meta, paths.splits_dir, "realnoise_test")
    clean_frame = select_split_metadata(meta, paths.splits_dir, "test")
    rng = np.random.default_rng(args.seed)
    pool_ids = rng.choice(len(clean_frame), size=min(args.n_synth_pool, len(clean_frame)), replace=False)
    pool_frame = clean_frame.iloc[np.sort(pool_ids)]

    out_dir = Path(args.output_dir) if args.output_dir else paths.outputs_dir / "realism" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("real noisy records ...", flush=True)
    real_res, real_df = _collect(real_frame, paths, fs, max_n=args.max_real or None)
    print(f"  {len(real_df)} usable of {len(real_frame)}", flush=True)
    print("clean records (estimator floor) ...", flush=True)
    floor_res, floor_df = _collect(pool_frame, paths, fs)

    results: dict[str, dict] = {}
    all_rows = [real_df.assign(source="real_noisy"), floor_df.assign(source="clean_floor")]
    arm_residuals: dict[str, list[np.ndarray]] = {}
    for arm in ARMS:
        print(f"arm {arm} ...", flush=True)
        arm_rng = np.random.default_rng(args.seed + 17 * (ARMS.index(arm) + 1))

        def transform(k: int, ecg_id: int, ecg: np.ndarray, _arm=arm, _rng=arm_rng) -> np.ndarray:
            mode, arm_cfg = _arm_config(_arm, cfg, _rng, tuple(args.synthetic_snr_range))
            out, _ = apply_stage2(
                ecg, fs_hz=float(fs), noise_pools_dir=paths.noise_pools_dir, mode=mode,
                seed=int(args.seed * 1_000_003 + ecg_id), noise_split="test", stage2_config=arm_cfg,
            )
            return out

        residuals, df = _collect(pool_frame, paths, fs, transform=transform)
        r_idx, s_idx = severity_match(
            real_df["residual_snr_db"].to_numpy(), df["residual_snr_db"].to_numpy(), np.random.default_rng(args.seed)
        )
        real_m, synth_m = real_df.iloc[r_idx], df.iloc[s_idx]
        aucs = [
            discriminator_auc(
                real_m[list(FEATURE_NAMES)].to_numpy(), synth_m[list(FEATURE_NAMES)].to_numpy(),
                np.random.default_rng(args.seed + s),
            )
            for s in range(5)
        ]
        ks = {name: ks_distance(real_m[name].to_numpy(), synth_m[name].to_numpy()) for name in FEATURE_NAMES}
        results[arm] = {
            "n_generated": int(len(df)),
            "n_matched_pairs": int(len(r_idx)),
            "discriminator_auc_mean": float(np.mean(aucs)),
            "discriminator_auc_std": float(np.std(aucs)),
            "ks_mean": float(np.mean(list(ks.values()))),
            "ks_by_feature": ks,
            "feature_means": {n: float(synth_m[n].mean()) for n in FEATURE_NAMES},
            "residual_snr_db_matched_mean": float(synth_m["residual_snr_db"].mean()),
        }
        arm_residuals[arm] = [residuals[i] for i in s_idx]
        all_rows.append(df.assign(source=arm))
        print(f"  matched={len(r_idx)}  AUC={results[arm]['discriminator_auc_mean']:.3f}  KS={results[arm]['ks_mean']:.3f}", flush=True)

    real_matched_means = {n: float(real_df[n].mean()) for n in FEATURE_NAMES}
    summary = {
        "n_real_usable": int(len(real_df)),
        "real_feature_means": real_matched_means,
        "clean_floor_feature_means": {n: float(floor_df[n].mean()) for n in FEATURE_NAMES},
        "real_residual_snr_db": {"mean": float(real_df["residual_snr_db"].mean()), "p10": float(real_df["residual_snr_db"].quantile(0.1)), "p90": float(real_df["residual_snr_db"].quantile(0.9))},
        "synthetic_snr_range_db": list(args.synthetic_snr_range),
        "arms": results,
        "interpretation": "AUC 0.5 = real and synthetic noise structure are indistinguishable; 1.0 = fully separable. Lower AUC and lower KS = more realistic.",
    }
    (out_dir / "realism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.concat(all_rows, ignore_index=True).to_csv(out_dir / "realism_features.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    f, p = mean_psd(real_res, float(fs))
    ax.semilogy(f, p, "k", lw=2, label="real noisy")
    f, p = mean_psd(floor_res, float(fs))
    ax.semilogy(f, p, "k--", lw=1, label="clean (estimator floor)")
    for arm in ARMS:
        f, p = mean_psd(arm_residuals[arm], float(fs))
        ax.semilogy(f, p, label=arm)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalised residual PSD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "psd.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(ARMS) + 1, figsize=(3.2 * (len(ARMS) + 1), 3.4))
    sets = {"real noisy": real_res, **arm_residuals}
    for ax, (name, res) in zip(axes, sets.items()):
        im = ax.imshow(mean_correlation_matrix(res), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(out_dir / "correlation.png", dpi=150)
    plt.close(fig)

    print(json.dumps({a: {k: v for k, v in r.items() if k in ("n_matched_pairs", "discriminator_auc_mean", "ks_mean")} for a, r in results.items()}, indent=2))
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
