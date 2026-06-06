from __future__ import annotations

import argparse

import numpy as np

from thesis_pipeline.corruption.snr import SNRController, compute_snr_db


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate SNR scaling correctness (power-based)")
    ap.add_argument("--snr-db", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol-db", type=float, default=0.2)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    clean = rng.normal(0.0, 1.0, size=(args.n, 12)).astype(np.float32)
    noise = rng.normal(0.0, 1.0, size=(args.n, 12)).astype(np.float32)

    scale = SNRController.compute_scaling(clean, noise, args.snr_db)
    scaled_noise = noise * scale

    achieved = compute_snr_db(clean, scaled_noise)
    err = achieved - args.snr_db

    print(f"target_snr_db={args.snr_db:.3f}")
    print(f"achieved_snr_db={achieved:.3f}")
    print(f"error_db={err:.3f}")

    if abs(err) > args.tol_db:
        raise SystemExit(
            f"SNR validation failed: |error|={abs(err):.3f} dB > tol={args.tol_db:.3f} dB"
        )


if __name__ == "__main__":
    main()
