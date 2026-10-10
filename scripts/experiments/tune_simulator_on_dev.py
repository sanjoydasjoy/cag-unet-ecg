"""Tune simulator parameters against REAL noisy records from the tuning-only set (realnoise_dev, folds 1-9).

Never touches realnoise_test (fold 10). Synthetic source records come from clean_val with the NSTDB *val* noise
segment. Each variant is scored by the structure-only realism test (WORK_PLAN 3.9): severity-matched
real-vs-synthetic discriminator AUC (0.5 = indistinguishable) and mean KS over amplitude-invariant features.

Usage (from ecg_thesis/):
    python scripts/experiments/tune_simulator_on_dev.py --n-real 200 --n-source 300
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
    residual_features,
    severity_match,
)
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import apply_stage2  # noqa: E402

SNR_RANGE = (0.0, 30.0)
OFF = {"enabled": False}
ALL = {"motion": True, "emg": True, "baseline": True, "powerline": True}


def _only(name: str) -> dict:
    return {k: (k == name) for k in ALL}


def variants() -> dict[str, tuple[str, dict]]:
    """name -> (stage2 mode, config overrides). Arms are evaluated additive-only (no lead-off / reversal)."""
    ele = {"lead_off": OFF, "reversal": OFF}
    return {
        "additive_legacy": ("baseline", {}),
        "dipole_default": ("dipole", {}),
        "electrode_default": ("electrode", {**ele}),
        "electrode_only_motion": ("electrode", {**ele, "components": _only("motion")}),
        "electrode_only_emg": ("electrode", {**ele, "components": _only("emg")}),
        "electrode_only_baseline": ("electrode", {**ele, "components": _only("baseline")}),
        "electrode_only_powerline": ("electrode", {**ele, "components": _only("powerline")}),
        "electrode_baseline_heavy": (
            "electrode",
            {**ele, "component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3, "powerline": 0.3}},
        ),
        "electrode_baseline_motion": (
            "electrode",
            {**ele, "component_alpha": {"baseline": 3.0, "motion": 2.0, "emg": 0.15, "powerline": 0.15}},
        ),
        "dipole_baseline_heavy": ("dipole", {"component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3}}),
        # Candidate adopted configuration: baseline-dominant mix, mains pickup rare (real annotated noise is
        # drift / static / bursts). Chosen from the single-component analysis, confirmed on a second dev subset.
        "electrode_tuned": (
            "electrode",
            {**ele, "component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3, "powerline": 0.1}},
        ),
        "electrode_tuned_pl005": (
            "electrode",
            {**ele, "component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3, "powerline": 0.05}},
        ),
    }


def build_config(name: str, mode: str, override: dict, cfg: dict, rng: np.random.Generator) -> dict:
    if mode == "baseline":
        c = copy.deepcopy(cfg["corruption"]["baseline"])
        shift = float(rng.uniform(*SNR_RANGE))
        for key in ("bw", "ma", "em"):
            lo, hi = c[key]["snr"]
            c[key]["snr"] = [lo + shift, hi + shift]
        return c
    c = copy.deepcopy(cfg["corruption"][mode])
    c.update(copy.deepcopy(override))
    c["snr_calibration"] = None
    c["snr_db_range"] = list(SNR_RANGE)
    return c


def collect(frame: pd.DataFrame, paths, fs: int, transform=None) -> pd.DataFrame:
    rows = []
    for k, (ecg_id, row) in enumerate(frame.iterrows()):
        ecg, _ = read_clean_ecg_time_lead(record_path(row, paths.ptbxl_root, fs), expected_fs=fs)
        if transform is not None:
            ecg = transform(int(ecg_id), ecg)
        res = beat_residual(ecg, float(fs))
        if res is None:
            continue
        feats = residual_features(res, float(fs))
        feats["ecg_id"] = int(ecg_id)
        rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--n-source", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--only", type=str, nargs="*", default=None, help="Subset of variant names")
    ap.add_argument("--output-dir", type=str, default=None)
    args = ap.parse_args()

    cfg, paths = load_config()
    fs = int(args.fs)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    rng = np.random.default_rng(args.seed)
    dev = select_split_metadata(meta, paths.splits_dir, "realnoise_dev")
    dev = dev.iloc[np.sort(rng.choice(len(dev), size=min(args.n_real, len(dev)), replace=False))]
    src = select_split_metadata(meta, paths.splits_dir, "val")
    src = src.iloc[np.sort(rng.choice(len(src), size=min(args.n_source, len(src)), replace=False))]

    out_dir = Path(args.output_dir) if args.output_dir else paths.outputs_dir / "tuning" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    real = collect(dev, paths, fs)
    print(f"real dev records usable: {len(real)}/{len(dev)}; residual SNR dB p5/p50/p95 = "
          f"{real['residual_snr_db'].quantile(0.05):.1f}/{real['residual_snr_db'].median():.1f}/{real['residual_snr_db'].quantile(0.95):.1f}", flush=True)
    floor = collect(src, paths, fs)
    print(f"clean estimator floor residual SNR dB median = {floor['residual_snr_db'].median():.1f}", flush=True)

    results: dict[str, dict] = {}
    names = args.only or list(variants())
    for name in names:
        mode, override = variants()[name]
        vrng = np.random.default_rng(args.seed + 101)

        def transform(ecg_id: int, ecg: np.ndarray, _m=mode, _o=override, _n=name, _r=vrng) -> np.ndarray:
            out, _ = apply_stage2(
                ecg, fs_hz=float(fs), noise_pools_dir=paths.noise_pools_dir, mode=_m,
                seed=int(args.seed * 1_000_003 + ecg_id), noise_split="val",
                stage2_config=build_config(_n, _m, _o, cfg, _r),
            )
            return out

        synth = collect(src, paths, fs, transform=transform)
        r_idx, s_idx = severity_match(real["residual_snr_db"].to_numpy(), synth["residual_snr_db"].to_numpy(), np.random.default_rng(args.seed))
        if len(r_idx) < 30:
            results[name] = {"n_pairs": int(len(r_idx)), "note": "too few severity-matched pairs"}
            print(f"{name:28s} pairs={len(r_idx)} (skipped)", flush=True)
            continue
        rm, sm = real.iloc[r_idx], synth.iloc[s_idx]
        aucs = [discriminator_auc(rm[list(FEATURE_NAMES)].to_numpy(), sm[list(FEATURE_NAMES)].to_numpy(), np.random.default_rng(args.seed + s)) for s in range(5)]
        ks = {f: ks_distance(rm[f].to_numpy(), sm[f].to_numpy()) for f in FEATURE_NAMES}
        results[name] = {
            "n_pairs": int(len(r_idx)),
            "auc": float(np.mean(aucs)),
            "ks_mean": float(np.mean(list(ks.values()))),
            "hf_40_100_logfrac": float(sm["logfrac_40_100Hz"].mean()),
            "ks_by_feature": ks,
        }
        print(f"{name:28s} pairs={len(r_idx):4d} AUC={results[name]['auc']:.3f} KS={results[name]['ks_mean']:.3f} HF40-100={results[name]['hf_40_100_logfrac']:.2f}", flush=True)

    summary = {
        "reference": "realnoise_dev (folds 1-9); realnoise_test NOT used",
        "n_real": int(len(real)),
        "real_hf_40_100_logfrac": float(real["logfrac_40_100Hz"].mean()),
        "real_residual_snr_db": {q: float(real["residual_snr_db"].quantile(v)) for q, v in (("p05", 0.05), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p95", 0.95))},
        "variants": results,
    }
    (out_dir / "tuning_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"real HF40-100 logfrac = {summary['real_hf_40_100_logfrac']:.2f}\noutputs: {out_dir}")


if __name__ == "__main__":
    main()
