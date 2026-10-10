from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption.engine import default_config
from thesis_pipeline.corruption.snr import compute_snr_db
from thesis_pipeline.corruption_latent.engine import default_latent_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead
from thesis_pipeline.data.splits import noise_split_for, select_split_metadata
from thesis_pipeline.pipeline.stage2_ops import apply_stage2


def _stable_seed(split: str, ecg_id: int, base_seed: int) -> int:
    payload = f"{split}:{ecg_id}:{base_seed}".encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()
    return int(h[:8], 16)


def _pick_path(row, ptbxl_root: Path, fs: int) -> Path:
    rel = str(row["filename_lr"]) if fs == 100 else str(row["filename_hr"])
    return ptbxl_root / rel


def _snr_for_pair(clean: np.ndarray, corrupted: np.ndarray) -> float:
    noise = np.asarray(corrupted, dtype=np.float64) - np.asarray(clean, dtype=np.float64)
    return float(compute_snr_db(clean, noise))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 2 corruption protocol by official PTB-XL folds")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=16)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--out-root", type=str, default="outputs/stage2/runs")
    args = ap.parse_args()

    cfg, paths = load_config()
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    splits = {name: select_split_metadata(df, paths.splits_dir, name) for name in ("train", "val", "test")}

    out_dir = Path(args.out_root) / datetime.now().strftime("%Y%m%d_%H%M%S_protocol")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "stage2_protocol_summary.csv"

    baseline_cfg = cfg.get("corruption", {}).get("baseline", None) or default_config()
    latent_cfg = cfg.get("corruption", {}).get("latent", None) or default_latent_config()

    limits = {"train": int(args.n_train), "val": int(args.n_val), "test": int(args.n_test)}
    rng_global = np.random.default_rng(args.base_seed)

    rows: list[dict[str, object]] = []
    for split_name in ("train", "val", "test"):
        split_df = splits[split_name]
        if split_df.empty:
            continue

        sample_n = min(limits[split_name], len(split_df))
        if split_name == "train":
            chosen = split_df.sample(n=sample_n, random_state=int(rng_global.integers(0, 1_000_000)))
        else:
            chosen = split_df.sample(n=sample_n, random_state=args.base_seed + (9 if split_name == "val" else 10))

        for ecg_id, row in chosen.iterrows():
            seed = _stable_seed(split_name, int(ecg_id), args.base_seed)
            base_path = _pick_path(row, paths.ptbxl_root, fs=args.fs)
            try:
                clean, _fields = read_clean_ecg_time_lead(base_path, expected_fs=int(args.fs))
            except ValueError:
                continue

            corr_base, _ = apply_stage2(
                clean,
                fs_hz=float(args.fs),
                noise_pools_dir=paths.noise_pools_dir,
                mode="baseline",
                seed=seed,
                noise_split=noise_split_for(split_name),
                stage2_config=baseline_cfg,
            )
            corr_lat, latent_state = apply_stage2(
                clean,
                fs_hz=float(args.fs),
                noise_pools_dir=paths.noise_pools_dir,
                mode="latent",
                seed=seed,
                noise_split=noise_split_for(split_name),
                stage2_config=latent_cfg,
            )
            params = latent_state.get("params", {})

            rows.append(
                {
                    "split": split_name,
                    "ecg_id": int(ecg_id),
                    "seed": seed,
                    "baseline_snr_db": _snr_for_pair(clean, corr_base),
                    "latent_snr_db": _snr_for_pair(clean, corr_lat),
                    "latent_motion_level": float(latent_state.get("motion_level", np.nan)),
                    "latent_contact_quality": float(latent_state.get("contact_quality", np.nan)),
                    "latent_electrode_stability": float(latent_state.get("electrode_stability", np.nan)),
                    "latent_emg_snr": float(params.get("emg", np.nan)),
                    "latent_bw_snr": float(params.get("bw", np.nan)),
                    "latent_dropout_prob": float(params.get("dropout", np.nan)),
                }
            )

    if not rows:
        raise SystemExit("No records processed (check fs and paths).")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote_csv={csv_path}")


if __name__ == "__main__":
    main()
