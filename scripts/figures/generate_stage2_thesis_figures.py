from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption.engine import default_config
from thesis_pipeline.corruption.sampler import NSTDBNoiseSampler
from thesis_pipeline.corruption.validation import welch_psd
from thesis_pipeline.corruption_latent.engine import default_latent_config
from thesis_pipeline.data.ptbxl import iter_sample_paths, load_ptbxl_metadata, read_clean_ecg_time_lead
from thesis_pipeline.pipeline.stage2_ops import apply_stage2


def _pick_record(fs: float, seed: int, ecg_id: int | None):
    _, paths = load_config()
    rng = np.random.default_rng(seed)
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)

    if ecg_id is not None:
        if ecg_id not in df.index:
            raise SystemExit(f"ecg_id {ecg_id} not in metadata")
        row = df.loc[ecg_id]
        base = paths.ptbxl_root / (str(row["filename_lr"]) if int(fs) == 100 else str(row["filename_hr"]))
        return ecg_id, base, paths, rng

    sampled = list(iter_sample_paths(df.sample(n=200, random_state=0), paths.ptbxl_root))
    sp = sampled[int(rng.integers(0, len(sampled)))]
    base = sp.lr_base if int(fs) == 100 else sp.hr_base
    return sp.ecg_id, base, paths, rng


def _find_zero_span(x: np.ndarray) -> tuple[int, int] | None:
    z = np.isclose(x, 0.0, atol=1e-8)
    if not np.any(z):
        return None
    idx = np.flatnonzero(z)
    start = idx[0]
    best = (start, start + 1)
    run_start = start
    prev = start
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        if (prev + 1 - run_start) > (best[1] - best[0]):
            best = (run_start, prev + 1)
        run_start = i
        prev = i
    if (prev + 1 - run_start) > (best[1] - best[0]):
        best = (run_start, prev + 1)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Stage 2 thesis figures")
    ap.add_argument("--fs", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ecg-id", type=int, default=None)
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out-root", type=str, default="outputs/stage2/thesis_figures")
    args = ap.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required") from e

    ecg_id, base_path, paths, rng = _pick_record(args.fs, args.seed, args.ecg_id)
    clean, fields = read_clean_ecg_time_lead(base_path, expected_fs=int(round(args.fs)))
    fs_hz = float(fields.get("fs", args.fs))
    lead = int(args.lead)
    if not (0 <= lead < clean.shape[1]):
        raise SystemExit(f"lead must be within [0,{clean.shape[1]-1}]")

    out_dir = Path(args.out_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    baseline, _ = apply_stage2(
        clean,
        fs_hz=fs_hz,
        noise_pools_dir=paths.noise_pools_dir,
        mode="baseline",
        seed=int(args.seed),
        noise_split="all",
        stage2_config=default_config(),
    )
    latent, latent_state = apply_stage2(
        clean,
        fs_hz=fs_hz,
        noise_pools_dir=paths.noise_pools_dir,
        mode="latent",
        seed=int(args.seed),
        noise_split="all",
        stage2_config=default_latent_config(),
    )
    latent_params = latent_state.get("params", {})

    n_show = int(min(clean.shape[0], args.seconds * fs_hz))
    t = np.arange(n_show) / fs_hz
    c = clean[:n_show, lead]
    b = baseline[:n_show, lead]
    l = latent[:n_show, lead]

    # 1) Main overlay: clean vs baseline vs latent
    fig, ax = plt.subplots(1, 1, figsize=(12, 4), constrained_layout=True)
    ax.plot(t, c, label="Clean", linewidth=1.2)
    ax.plot(t, b, label="Baseline corrupted", linewidth=1.0, alpha=0.9)
    ax.plot(t, l, label="Latent corrupted", linewidth=1.0, alpha=0.9)
    ax.set_title(f"Clean vs Corrupted ECG (ecg_id={ecg_id}, lead={lead}, fs={fs_hz})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right")
    fig.savefig(plots_dir / "fig1_clean_vs_baseline_vs_latent_overlay.png", dpi=170)
    plt.close(fig)

    # 2) Baseline vs latent side-by-side
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True, constrained_layout=True)
    ax[0].plot(t, c, label="Clean", linewidth=1.2)
    ax[0].plot(t, b, label="Baseline", linewidth=1.0, alpha=0.9)
    ax[0].set_title("Baseline (independent/random)")
    ax[1].plot(t, c, label="Clean", linewidth=1.2)
    ax[1].plot(t, l, label="Latent", linewidth=1.0, alpha=0.9)
    ax[1].set_title("Latent (correlated)")
    for a in ax:
        a.set_xlabel("Time (s)")
        a.set_ylabel("Amplitude")
        a.legend(loc="upper right")
    fig.savefig(plots_dir / "fig2_baseline_vs_latent_side_by_side.png", dpi=170)
    plt.close(fig)

    # 3) PSD clean vs corrupted + frequency bands
    f_clean, p_clean = welch_psd(c, fs_hz)
    f_base, p_base = welch_psd((b - c), fs_hz)
    f_lat, p_lat = welch_psd((l - c), fs_hz)
    fig, ax = plt.subplots(1, 1, figsize=(12, 4), constrained_layout=True)
    ax.semilogy(f_clean, p_clean + 1e-18, label="Clean ECG")
    ax.semilogy(f_base, p_base + 1e-18, label="Injected noise (baseline)")
    ax.semilogy(f_lat, p_lat + 1e-18, label="Injected noise (latent)")
    ax.axvspan(0.0, 0.5, alpha=0.12, color="tab:blue", label="BW dominant band")
    ax.axvspan(20.0, min(150.0, fs_hz / 2.0), alpha=0.10, color="tab:red", label="EMG band")
    ax.set_xlim(0.0, min(200.0, fs_hz / 2.0))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title("PSD Analysis: Clean vs Corrupted")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(plots_dir / "fig3_psd_clean_vs_corrupted.png", dpi=170)
    plt.close(fig)

    # 4) Structural dropout example (forced)
    drop_cfg = {
        "bw": {"enabled": False},
        "ma": {"enabled": False},
        "em": {"enabled": False},
        "structural": {"enabled": True, "prob": 1.0, "length": int(round(fs_hz * 1.2))},
    }
    forced_dropout, _ = apply_stage2(
        clean,
        fs_hz=fs_hz,
        noise_pools_dir=paths.noise_pools_dir,
        mode="baseline",
        seed=int(args.seed + 123),
        noise_split="all",
        stage2_config=drop_cfg,
    )
    d = forced_dropout[:n_show, lead]
    span = _find_zero_span(d)
    fig, ax = plt.subplots(1, 1, figsize=(12, 4), constrained_layout=True)
    ax.plot(t, c, label="Clean", linewidth=1.2)
    ax.plot(t, d, label="Dropout example", linewidth=1.0, alpha=0.9)
    if span is not None:
        s0, s1 = span
        ax.axvspan(t[s0], t[min(s1 - 1, len(t) - 1)], color="tab:orange", alpha=0.25, label="Dropout region")
    ax.set_title("Structural Failure Example (flatline/dropout)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right")
    fig.savefig(plots_dir / "fig4_structural_dropout_example.png", dpi=170)
    plt.close(fig)

    # 5) Optional: NSTDB pool PSD snapshot
    sampler = NSTDBNoiseSampler(paths.noise_pools_dir, fs_hz=fs_hz, noise_split="all", rng=np.random.default_rng(args.seed))
    fig, ax = plt.subplots(1, 1, figsize=(12, 4), constrained_layout=True)
    for kind in ("bw", "ma", "em"):
        n = sampler.sample(kind, int(min(clean.shape[0], fs_hz * args.seconds)))
        f, p = welch_psd(n, fs_hz)
        ax.semilogy(f, p + 1e-18, label=kind)
    ax.axvspan(0.0, 0.5, alpha=0.12, color="tab:blue", label="BW band")
    ax.axvspan(20.0, min(150.0, fs_hz / 2.0), alpha=0.10, color="tab:red", label="EMG band")
    ax.set_xlim(0.0, min(200.0, fs_hz / 2.0))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title("NSTDB Noise Pool PSD Snapshot")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(plots_dir / "fig5_nstdb_noise_pool_psd_snapshot.png", dpi=170)
    plt.close(fig)

    summary = out_dir / "summary.txt"
    summary.write_text(
        "\n".join(
            [
                f"run_dir={out_dir}",
                f"ecg_id={ecg_id}",
                f"lead={lead}",
                f"fs_hz={fs_hz}",
                f"latent_state={latent_state}",
                f"latent_params={latent_params}",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote_dir={out_dir}")


if __name__ == "__main__":
    main()
