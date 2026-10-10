from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption.engine import default_config
from thesis_pipeline.corruption.validation import welch_psd
from thesis_pipeline.corruption_latent.engine import default_latent_config
from thesis_pipeline.data.ptbxl import iter_sample_paths, load_ptbxl_metadata, read_clean_ecg_time_lead
from thesis_pipeline.pipeline.stage2_ops import apply_stage2


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize clean vs corrupted ECG (time + PSD)")
    ap.add_argument("--fs", type=float, default=500.0, help="100 for low-rate, 500 for high-rate")
    ap.add_argument("--system", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ecg-id", type=int, default=None, help="Optional ecg_id to plot")
    ap.add_argument("--lead", type=int, default=1, help="Lead index (0-based)")
    ap.add_argument("--seconds", type=float, default=10.0, help="Window length to display")
    ap.add_argument("--out", type=str, default=None, help="Optional output PNG path")
    args = ap.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required for this visualization script") from e

    _, paths = load_config()
    rng = np.random.default_rng(args.seed)

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    if args.ecg_id is not None:
        if args.ecg_id not in df.index:
            raise SystemExit(f"ecg_id {args.ecg_id} not in metadata")
        row = df.loc[args.ecg_id]
        base = paths.ptbxl_root / (str(row["filename_lr"]) if int(args.fs) == 100 else str(row["filename_hr"]))
        chosen = (args.ecg_id, base)
    else:
        sampled = list(iter_sample_paths(df.sample(n=200, random_state=0), paths.ptbxl_root))
        sp = sampled[int(rng.integers(0, len(sampled)))]
        base = sp.lr_base if int(args.fs) == 100 else sp.hr_base
        chosen = (sp.ecg_id, base)

    ecg_id, base_path = chosen
    clean, fields = read_clean_ecg_time_lead(base_path, expected_fs=int(round(args.fs)))
    fs_hz = float(fields.get("fs", args.fs))

    stage2_cfg = default_config() if args.system == "baseline" else default_latent_config()
    corrupted, latent_state = apply_stage2(
        clean,
        fs_hz=fs_hz,
        noise_pools_dir=paths.noise_pools_dir,
        mode=args.system,
        seed=int(args.seed),
        noise_split="all",
        stage2_config=stage2_cfg,
    )
    if args.system == "latent":
        print("latent_state=", {k: v for k, v in latent_state.items() if k != "params"})
        print("latent_params=", latent_state.get("params", {}))
    overlay_label = f"corrupted ({args.system})"

    lead = int(args.lead)
    if not (0 <= lead < clean.shape[1]):
        raise SystemExit(f"lead must be within [0,{clean.shape[1]-1}]")

    n_show = int(min(clean.shape[0], args.seconds * fs_hz))
    t = np.arange(n_show) / fs_hz
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)

    ax[0].plot(t, clean[:n_show, lead], label="clean", linewidth=1.0)
    ax[0].plot(t, corrupted[:n_show, lead], label=overlay_label, linewidth=1.0, alpha=0.8)
    ax[0].set_title(f"PTB-XL ecg_id={ecg_id} lead={lead} fs={fs_hz} system={args.system}")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("amplitude")
    ax[0].legend(loc="upper right")

    f1, p1 = welch_psd(clean[:, lead], fs_hz)
    f2, p2 = welch_psd(corrupted[:, lead], fs_hz)
    ax[1].semilogy(f1, p1 + 1e-18, label="clean")
    ax[1].semilogy(f2, p2 + 1e-18, label=overlay_label)
    ax[1].set_xlabel("frequency (Hz)")
    ax[1].set_ylabel("PSD")
    ax[1].legend(loc="upper right")

    out = Path(args.out) if args.out else Path(f"outputs/stage2/plots/corruption_{ecg_id}_{args.system}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote={out}")


if __name__ == "__main__":
    main()
