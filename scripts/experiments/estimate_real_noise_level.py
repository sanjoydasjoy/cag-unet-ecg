"""Validate a noise-level (total SNR) estimator by injection, then apply it to real noisy PTB-XL records.

Train:    clean_train records + injected noise (random arm: additive / dipole / electrode, known SNR in [-5, 35] dB)
Validate: clean_val records + injected noise (held-out records, NSTDB val noise segment) -> error by true-SNR bin
Floor:    the estimator on UN-corrupted clean_val records (what a "noise-free" record is estimated as)
Apply:    realnoise_dev records (tuning set; fold 10 is not used) -> estimated SNR distribution, and by the
          annotation words leicht / mittel / stark where present (ordinal sanity check).

Usage (from ecg_thesis/):  python scripts/experiments/estimate_real_noise_level.py
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.corruption_electrode.severity import total_snr_db  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.noise_level import NoiseLevelModel, noise_features  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import apply_stage2  # noqa: E402

ARMS = ("baseline", "dipole", "electrode")


def inject(arm: str, snr_db: float, cfg: dict) -> dict:
    c = copy.deepcopy(cfg["corruption"][arm])
    if arm == "baseline":
        c.pop("total_snr_calibration", None)
        c["total_snr_db_range"] = [snr_db, snr_db]
        c["structural"] = {"enabled": False}
    else:
        c["snr_calibration"] = None
        c["snr_db_range"] = [snr_db, snr_db]
        if arm == "electrode":
            c["lead_off"] = {"enabled": False}
            c["reversal"] = {"enabled": False}
    return c


def synth_set(frame: pd.DataFrame, paths, cfg: dict, split: str, fs: int, rng: np.random.Generator, tag: int):
    feats, truth, arms = [], [], []
    for i, (ecg_id, row) in enumerate(frame.iterrows()):
        ecg, _ = read_clean_ecg_time_lead(record_path(row, paths.ptbxl_root, fs), expected_fs=fs)
        arm = ARMS[int(rng.integers(0, len(ARMS)))]
        snr = float(rng.uniform(-5.0, 35.0))
        out, _ = apply_stage2(
            ecg, fs_hz=float(fs), noise_pools_dir=paths.noise_pools_dir, mode=arm,
            seed=int(tag * 1_000_003 + ecg_id), noise_split=split, stage2_config=inject(arm, snr, cfg),
        )
        f = noise_features(out.astype(np.float64), float(fs))
        if f is None:
            continue
        feats.append(f)
        truth.append(total_snr_db(ecg, out))
        arms.append(arm)
    return np.asarray(feats), np.asarray(truth), np.asarray(arms)


def plain_set(frame: pd.DataFrame, paths, fs: int) -> tuple[np.ndarray, list[int]]:
    feats, ids = [], []
    for ecg_id, row in frame.iterrows():
        ecg, _ = read_clean_ecg_time_lead(record_path(row, paths.ptbxl_root, fs), expected_fs=fs)
        f = noise_features(ecg.astype(np.float64), float(fs))
        if f is not None:
            feats.append(f)
            ids.append(int(ecg_id))
    return np.asarray(feats), ids


def severity_word(row: pd.Series) -> str | None:
    text = " ".join(str(row.get(c, "")) for c in ("static_noise", "baseline_drift", "burst_noise")).lower()
    for word, key in (("stark", "strong"), ("mittel", "medium"), ("leicht", "light")):
        if re.search(word, text):
            return key
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-floor", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--output-dir", type=str, default=None)
    args = ap.parse_args()

    cfg, paths = load_config()
    fs = int(args.fs)
    rng = np.random.default_rng(args.seed)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)

    def pick(name: str, n: int) -> pd.DataFrame:
        df = select_split_metadata(meta, paths.splits_dir, name)
        return df.iloc[np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False))]

    train_df, val_df, floor_df, real_df = pick("train", args.n_train), pick("val", args.n_val), pick("val", args.n_floor), pick("realnoise_dev", args.n_real)
    out_dir = Path(args.output_dir) if args.output_dir else paths.outputs_dir / "noise_level" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("training set (injection) ...", flush=True)
    xt, yt, _ = synth_set(train_df, paths, cfg, "train", fs, np.random.default_rng(args.seed + 1), 1)
    model = NoiseLevelModel.fit(xt, yt)
    print("held-out validation (injection) ...", flush=True)
    xv, yv, av = synth_set(val_df, paths, cfg, "val", fs, np.random.default_rng(args.seed + 2), 2)
    pv = model.predict(xv)

    bins = [(-5, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35)]
    table = []
    for lo, hi in bins:
        sel = (yv >= lo) & (yv < hi)
        if sel.sum() >= 5:
            err = pv[sel] - yv[sel]
            table.append({"true_snr_db": f"{lo}..{hi}", "n": int(sel.sum()), "bias_db": float(err.mean()), "mae_db": float(np.abs(err).mean())})
    by_arm = {a: float(np.abs(pv[av == a] - yv[av == a]).mean()) for a in ARMS if (av == a).sum() > 5}

    print("floor (un-corrupted clean records) ...", flush=True)
    xf, _ = plain_set(floor_df, paths, fs)
    pf = model.predict(xf)
    print("real noisy dev records ...", flush=True)
    xr, ids = plain_set(real_df, paths, fs)
    pr = model.predict(xr)

    words = {i: severity_word(real_df.loc[i]) for i in ids}
    by_word = {}
    for w in ("light", "medium", "strong"):
        sel = np.asarray([words[i] == w for i in ids])
        if sel.sum() >= 3:
            by_word[w] = {"n": int(sel.sum()), "median_snr_db": float(np.median(pr[sel]))}
    other = np.asarray([words[i] is None for i in ids])

    q = lambda a: {k: float(np.quantile(a, v)) for k, v in (("p05", .05), ("p25", .25), ("p50", .5), ("p75", .75), ("p95", .95))}  # noqa: E731
    summary = {
        "n_train": int(len(yt)), "n_val": int(len(yv)),
        "validation_overall_mae_db": float(np.abs(pv - yv).mean()),
        "validation_by_true_snr": table,
        "validation_mae_by_arm": by_arm,
        "clean_records_estimated_snr_db": q(pf),
        "real_noisy_dev_estimated_snr_db": q(pr),
        "real_by_annotation_word": by_word,
        "real_without_severity_word_median_db": float(np.median(pr[other])) if other.any() else None,
        "reference": "realnoise_dev (folds 1-9); realnoise_test NOT used",
    }
    (out_dir / "noise_level_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "noise_level_model.json").write_text(json.dumps(model.to_dict()) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
