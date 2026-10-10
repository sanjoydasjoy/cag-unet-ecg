"""Measure the additive arm's total-corruption SNR distribution on clean_train (WORK_PLAN 3.7).

Writes data/calibration/severity_additive_train.json (101 quantiles). The dipole and electrode arms draw
their additive-artifact SNR from this table so that all arms have matched severity. Frozen like the split
manifests: refuses to overwrite unless --overwrite (needs approval logged in RESEARCH_LOCK.md).

Usage (from ecg_thesis/):
    python scripts/setup/calibrate_severity.py --n-records 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.corruption_electrode.severity import N_QUANTILES, total_snr_db  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.data.splits import MANIFEST_INFO_FILE, select_split_metadata  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path, record_seed  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import apply_stage2  # noqa: E402


WIDE_MIXTURE = {
    "real_like": {"weight": 0.7, "snr_db_uniform": [5.0, 30.0]},
    "stress": {"weight": 0.3, "snr_db_uniform": [-5.0, 5.0]},
}


def write_wide_table(overwrite: bool) -> None:
    """Severity used by all arms from the research-lock update of 2026-10-10.

    Real annotated-noisy PTB-XL records are mild: their estimated total SNR spans ~2 dB (noisiest 5 %) to
    above ~15 dB (median), so 70 % of draws are real-like (5-30 dB). 30 % keep the harsh regime of the original
    additive arm (-5 to 5 dB) as a stress condition. Deterministic: 400k seeded draws -> 101 quantiles.
    """
    out_path = Path(__file__).resolve().parents[2] / "data" / "calibration" / "severity_wide_train.json"
    if out_path.exists() and not overwrite:
        raise SystemExit(f"{out_path} exists and is frozen. Use --overwrite only with approval recorded in the lock.")
    rng = np.random.default_rng(0)
    n = 400_000
    pick = rng.random(n) < WIDE_MIXTURE["real_like"]["weight"]
    lo, hi = WIDE_MIXTURE["real_like"]["snr_db_uniform"]
    slo, shi = WIDE_MIXTURE["stress"]["snr_db_uniform"]
    snr = np.where(pick, rng.uniform(lo, hi, n), rng.uniform(slo, shi, n))
    quantiles = np.quantile(snr, np.linspace(0.0, 1.0, N_QUANTILES))
    payload = {
        "description": "Wide severity distribution (total additive-artifact SNR, dB) shared by all noise arms",
        "mixture": WIDE_MIXTURE,
        "n_samples": n,
        "seed": 0,
        "snr_db_quantiles": [float(v) for v in quantiles],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"written {out_path}; quantiles 0/25/50/75/100:", [round(float(quantiles[i]), 2) for i in (0, 25, 50, 75, 100)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-records", type=int, default=1000)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--wide", action="store_true", help="Write the wide real-like + stress severity table (no data needed)")
    args = ap.parse_args()

    if args.wide:
        write_wide_table(args.overwrite)
        return

    cfg, paths = load_config()
    out_path = paths.project_root / "data" / "calibration" / "severity_additive_train.json"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists and is frozen. Use --overwrite only with approval recorded in the lock.")

    meta = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, "train")
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(meta), size=min(args.n_records, len(meta)), replace=False)
    snrs: list[float] = []
    for k, idx in enumerate(chosen):
        ecg_id = int(meta.index[idx])
        clean, _ = read_clean_ecg_time_lead(record_path(meta.iloc[idx], paths.ptbxl_root, args.fs), expected_fs=args.fs)
        corrupted, _ = apply_stage2(
            clean,
            fs_hz=float(args.fs),
            noise_pools_dir=paths.noise_pools_dir,
            mode="baseline",
            seed=record_seed("train", ecg_id, args.seed, 0),
            noise_split="train",
            stage2_config=cfg["corruption"]["baseline"],
        )
        snrs.append(total_snr_db(clean, corrupted))
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(chosen)}", flush=True)

    arr = np.asarray(snrs)
    quantiles = np.quantile(arr, np.linspace(0.0, 1.0, N_QUANTILES))
    manifest_info = json.loads((paths.splits_dir / MANIFEST_INFO_FILE).read_text(encoding="utf-8"))
    payload = {
        "description": "Additive arm total corruption SNR (dB) on clean_train, NSTDB train noise segment",
        "n_records": int(len(arr)),
        "seed": int(args.seed),
        "split_manifest_sha256": manifest_info["clean_train"]["sha256"],
        "mean_db": float(arr.mean()),
        "std_db": float(arr.std()),
        "snr_db_quantiles": [float(v) for v in quantiles],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "snr_db_quantiles"}, indent=2))
    print("quantiles 0/10/25/50/75/90/100:", [round(float(quantiles[i]), 2) for i in (0, 10, 25, 50, 75, 90, 100)])
    print(f"digest={hashlib.sha256(out_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
