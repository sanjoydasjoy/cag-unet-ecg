from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from thesis_pipeline.corruption_latent.mapper import ConditionMapper
from thesis_pipeline.corruption_latent.state_sampler import LatentStateSampler

SNR_MIN = -5.0
SNR_MAX = 30.0


def _beta_to_snr(beta_value: float) -> float:
    return float(SNR_MAX - beta_value * (SNR_MAX - SNR_MIN))


def _sample_baseline_pairs(n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = np.zeros((n_samples, 2), dtype=np.float64)  # [emg(ma), bw]

    for i in range(n_samples):
        # Fair baseline: independent draws from same beta(2,5) marginal family.
        emg_beta = float(rng.beta(2.0, 5.0))
        bw_beta = float(rng.beta(2.0, 5.0))
        points[i, 0] = _beta_to_snr(emg_beta)
        points[i, 1] = _beta_to_snr(bw_beta)
    return points


def _sample_latent_pairs(n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state_sampler = LatentStateSampler(rng)
    mapper = ConditionMapper()
    points = np.zeros((n_samples, 2), dtype=np.float64)  # [emg, bw]

    for i in range(n_samples):
        state = state_sampler.sample_state()
        params = mapper.map(state)
        points[i, 0] = float(params["emg"])
        points[i, 1] = float(params["bw"])
    return points


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def _plot_panel(fig, panel_spec, x: np.ndarray, y: np.ndarray, title: str, color: str, r_value: float) -> None:
    sub = panel_spec.subgridspec(
        nrows=2,
        ncols=2,
        width_ratios=(4.0, 1.2),
        height_ratios=(1.2, 4.0),
        wspace=0.05,
        hspace=0.05,
    )
    ax_histx = fig.add_subplot(sub[0, 0])
    ax_scatter = fig.add_subplot(sub[1, 0], sharex=ax_histx)
    ax_histy = fig.add_subplot(sub[1, 1], sharey=ax_scatter)

    ax_scatter.scatter(x, y, s=14, alpha=0.55, color=color, edgecolors="none")
    ax_scatter.set_xlabel("EMG SNR (dB)")
    ax_scatter.set_ylabel("BW SNR (dB)")
    ax_scatter.set_xlim(SNR_MIN, SNR_MAX)
    ax_scatter.set_ylim(SNR_MIN, SNR_MAX)
    ax_scatter.set_title(title)
    ax_scatter.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    ax_scatter.text(
        0.03,
        0.96,
        f"Pearson r = {r_value:.3f}",
        transform=ax_scatter.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="0.6"),
    )

    bins = np.linspace(SNR_MIN, SNR_MAX, 31)
    ax_histx.hist(x, bins=bins, color=color, alpha=0.75)
    ax_histx.set_xlim(SNR_MIN, SNR_MAX)
    ax_histx.set_ylabel("Count")
    ax_histx.grid(alpha=0.2, linestyle=":")
    ax_histx.tick_params(labelbottom=False)

    ax_histy.hist(y, bins=bins, orientation="horizontal", color=color, alpha=0.75)
    ax_histy.set_ylim(SNR_MIN, SNR_MAX)
    ax_histy.set_xlabel("Count")
    ax_histy.grid(alpha=0.2, linestyle=":")
    ax_histy.tick_params(labelleft=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare baseline vs latent SNR coupling statistics")
    ap.add_argument("--n", type=int, default=1000, help="Samples per engine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="outputs/stage2/thesis_figures")
    args = ap.parse_args()

    n = int(args.n)
    baseline = _sample_baseline_pairs(n, args.seed)
    latent = _sample_latent_pairs(n, args.seed)

    baseline_r = _pearson_r(baseline[:, 0], baseline[:, 1])
    latent_r = _pearson_r(latent[:, 0], latent[:, 1])

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required for plotting") from e

    run_dir = Path(args.out_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = run_dir / "plots"
    stats_dir = run_dir / "stats"
    plots_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 7), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, wspace=0.12)
    _plot_panel(fig, outer[0], baseline[:, 0], baseline[:, 1], "Baseline CorruptionMixer", "tab:blue", baseline_r)
    _plot_panel(fig, outer[1], latent[:, 0], latent[:, 1], "Latent CorruptionMixer", "tab:orange", latent_r)
    fig.suptitle(f"EMG vs BW SNR Coupling (n={n} per system)", fontsize=14)

    fig_path = plots_dir / "snr_correlation_scatter_with_marginals.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    txt = "\n".join(
        [
            f"n_samples={n}",
            f"seed={args.seed}",
            f"snr_range=[{SNR_MIN},{SNR_MAX}]",
            "baseline_marginal=beta(2,5) independent",
            "latent_marginal=beta(2,5) transformed via coupled state",
            f"baseline_pearson_r={baseline_r:.6f}",
            f"latent_pearson_r={latent_r:.6f}",
            f"figure={fig_path}",
        ]
    )
    (stats_dir / "snr_correlation_stats.txt").write_text(txt, encoding="utf-8")

    print(f"baseline_pearson_r={baseline_r:.6f}")
    print(f"latent_pearson_r={latent_r:.6f}")
    print(f"wrote_figure={fig_path}")
    print(f"wrote_stats={stats_dir / 'snr_correlation_stats.txt'}")


if __name__ == "__main__":
    main()
