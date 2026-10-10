from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption.sampler import NSTDBNoiseSampler
from thesis_pipeline.corruption.validation import validate_noise_psd, welch_psd


def main() -> None:
    ap = argparse.ArgumentParser(description="PSD sanity checks for NSTDB noise pools")
    ap.add_argument("--fs", type=float, default=500.0)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None, help="Optional PNG path for PSD distribution plot")
    args = ap.parse_args()

    _, paths = load_config()
    rng = np.random.default_rng(args.seed)
    sampler = NSTDBNoiseSampler(paths.noise_pools_dir, fs_hz=args.fs, noise_split="all", rng=rng)
    print("available_noise_types=", sampler.available_noise_types())

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for kind in ("bw", "ma", "em"):
        try:
            noise = sampler.sample(kind, args.n)
        except FileNotFoundError:
            print(f"missing_noise_pool kind={kind} (skipping)")
            continue

        res = validate_noise_psd(noise, fs_hz=args.fs, kind=kind)
        freqs, psd = welch_psd(noise, fs_hz=args.fs)
        results[kind] = (freqs, psd)

        print(
            f"{kind}: low(<0.5Hz)={res.low_band_fraction:.3f} "
            f"mid(0.5-20Hz)={res.mid_band_fraction:.3f} "
            f"high(20-nyq)={res.high_band_fraction:.3f} "
            f"bw(0-0.5Hz)={res.bw_band_fraction:.3f} "
            f"emg(20-150Hz)={res.emg_band_fraction:.3f}"
        )

        if kind == "bw":
            print(f"verify_bw_dominance={res.bw_band_fraction > 0.50}")
        if kind == "ma":
            print(f"verify_emg_band_presence={res.emg_band_fraction > 0.30}")

    if args.out and results:
        try:
            import matplotlib.pyplot as plt
        except Exception as e:
            raise RuntimeError("matplotlib is required for PSD plotting") from e

        fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
        for kind, (freqs, psd) in results.items():
            ax.semilogy(freqs, psd + 1e-18, label=kind)

        ax.axvspan(0.0, 0.5, alpha=0.12, color="tab:blue", label="BW band (0-0.5Hz)")
        ax.axvspan(20.0, min(150.0, args.fs / 2.0), alpha=0.10, color="tab:red", label="EMG band (20-150Hz)")
        ax.set_xlim(0.0, min(200.0, args.fs / 2.0))
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("PSD")
        ax.set_title("NSTDB noise pool PSD distributions")
        ax.legend(loc="upper right", fontsize=8)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"wrote_psd_plot={out_path}")


if __name__ == "__main__":
    main()
