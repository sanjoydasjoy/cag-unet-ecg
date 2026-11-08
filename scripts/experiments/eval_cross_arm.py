"""Per-record evaluation of trained checkpoints on every noise arm (train arm x eval arm matrix).

For each eval arm and each batch the corruption (Stage 2 + filter + Stage 3) is computed ONCE and shared by all
checkpoints, so every model sees the identical noisy input. One row per (checkpoint, eval arm, record) is written:
output / input RMSE in mV (reference-based, same definition as training), per-lead output RMSE and the simulator's
ground-truth severity. Use --split val for development; the test split is touched only for the final report.

Example (Kaggle):
  python -u scripts/experiments/eval_cross_arm.py --runs-root /kaggle/input/<ckpt-dataset> --split val \
      --out /kaggle/working/eval/per_record_val.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import os

# Single-threaded NumPy/SciPy: the per-record Stage 2 work is ~2x faster this way, and DataLoader workers
# parallelize across records instead (measured 0.342 -> 0.088 s per batch of 8 with 3 workers).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.experiment.baff_batching import iter_ordered_batches  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.evaluation.denoisers import collect_checkpoints, load_denoiser  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

ARMS = ("baseline", "dipole", "electrode")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
STANDARD = ("snr_db", "ssd", "mad", "prd", "cos", "pcc")


def _rmse_per_record(err_mv: torch.Tensor) -> torch.Tensor:
    """(B, T, C) error in mV -> (B,) root-mean-square over time and leads."""
    return torch.sqrt((err_mv.double() ** 2).mean(dim=(1, 2)))


def standard_metrics(clean: torch.Tensor, est: torch.Tensor) -> dict[str, np.ndarray]:
    """Field-standard per-record metrics, computed per lead and averaged over the 12 leads: SNR (dB), and SSD, MAD, PRD, cosine
    similarity as defined in DeepFilter / DeScoD-ECG (PRD with the mean-subtracted denominator), plus Pearson correlation."""
    x, y = clean.double(), est.double()
    err = x - y
    eps = 1e-12
    ssd = (err ** 2).sum(dim=1)
    xc, yc = x - x.mean(dim=1, keepdim=True), y - y.mean(dim=1, keepdim=True)
    out = {
        "snr_db": 10 * torch.log10(((x ** 2).sum(dim=1) + eps) / (ssd + eps)),
        "ssd": ssd,
        "mad": err.abs().amax(dim=1),
        "prd": 100 * torch.sqrt(ssd / ((xc ** 2).sum(dim=1) + eps)),
        "cos": (x * y).sum(dim=1) / (x.norm(dim=1) * y.norm(dim=1) + eps),
        "pcc": (xc * yc).sum(dim=1) / (xc.norm(dim=1) * yc.norm(dim=1) + eps),
    }
    return {k: v.mean(dim=1).cpu().numpy() for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", nargs="+", required=True, help="Folder(s) searched recursively for best_model.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = whole split")
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--require-tag", default=None, help="Only runs whose folder name contains this tag (e.g. _conv_)")
    ap.add_argument("--max-minutes", type=float, default=0, help="Stop cleanly (partial CSV kept) after this many minutes; 0 = no cap")
    ap.add_argument("--crop-samples", type=int, default=0, help="Debug only: crop every record (CPU smoke tests)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    apply_determinism(seed=int(args.base_seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    eval_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, str(args.split))

    ckpts = collect_checkpoints(args.runs_root, require=args.require_tag)
    models = [load_denoiser(ck, noise_pools_dir=paths.noise_pools_dir, device=device) for ck in ckpts]
    print(f"{len(models)} checkpoints: {[(m.name, m.label, m.train_arm) for m in models]}", flush=True)
    # Stage 2/3 depends only on the shared runtime settings (device filter, scale floor), identical for every model.
    graph0 = FailureAwarePhysioPipelineTorch(
        fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device, model_variant="m0",
        settings=RuntimeSettings.from_config(cfg),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["checkpoint", "label", "kind", "train_arm", "eval_arm", "split", "ecg_id", "out_rmse_mv", "in_rmse_mv", "sev_mean", "sev_max_lead"] + [
        f"out_rmse_{n}" for n in LEADS
    ] + [f"{side}_{k}" for side in ("in", "out") for k in STANDARD]
    n_rows = 0
    t0 = time.perf_counter()
    n_per_arm = (len(eval_df) + int(args.batch_size) - 1) // int(args.batch_size)
    if int(args.max_batches) > 0:
        n_per_arm = min(n_per_arm, int(args.max_batches))
    total_batches, done_batches, stopped = n_per_arm * len(args.arms), 0, False
    with out_path.open("w", newline="", encoding="utf-8") as fh, torch.no_grad():
        writer = csv.writer(fh)
        writer.writerow(header)
        for arm in args.arms:
            batches = iter_ordered_batches(
                eval_df,
                split_name=str(args.split),
                ptbxl_root=paths.ptbxl_root,
                fs=500,
                batch_size=int(args.batch_size),
                base_seed=int(args.base_seed),
                mode=arm,
                stage2_config=stage2_config_for(cfg, arm),
                max_batches=int(args.max_batches),
            )
            for bi, batch in enumerate(batches):
                clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
                if int(args.crop_samples) > 0:
                    clean = clean[:, : int(args.crop_samples)]
                clean_mv, _s2, clean_norm, stage3, norm_median, norm_scale, gt = graph0._stage2_stage3(
                    clean=clean,
                    mode=arm,
                    seed=batch_seed(batch),
                    stage2_config=batch.get("stage2_config"),
                    noise_split=str(batch["noise_split"]),
                    return_gt=True,
                )
                bs = batch_seed(batch)
                mc_seed = int(bs[0]) if isinstance(bs, list) else int(bs)
                in_rmse = _rmse_per_record(stage3 * norm_scale + norm_median - clean_mv).cpu().numpy()
                lead_sev = torch.as_tensor(gt["lead"]).float()  # (B, T, 12)
                sev_mean = lead_sev.mean(dim=(1, 2)).cpu().numpy()
                sev_max = lead_sev.mean(dim=1).max(dim=1).values.cpu().numpy()
                in_std = standard_metrics(clean_mv, stage3 * norm_scale + norm_median)
                for m in models:
                    torch.manual_seed(mc_seed)  # same MC-dropout draw for every checkpoint
                    recon, _rel = m.run(stage3, clean_norm)
                    err = recon * norm_scale + norm_median - clean_mv
                    if not bool(torch.isfinite(err).all().item()):
                        raise RuntimeError(f"Non-finite output: checkpoint={m.name} arm={arm} batch={bi}")
                    out_rmse = _rmse_per_record(err).cpu().numpy()
                    lead_rmse = torch.sqrt((err.double() ** 2).mean(dim=1)).cpu().numpy()  # (B, 12)
                    out_std = standard_metrics(clean_mv, recon * norm_scale + norm_median)
                    for j, ecg_id in enumerate(batch["ecg_ids"]):
                        writer.writerow(
                            [m.name, m.label, m.kind, m.train_arm, arm, args.split, int(ecg_id), f"{out_rmse[j]:.6f}", f"{in_rmse[j]:.6f}",
                             f"{sev_mean[j]:.5f}", f"{sev_max[j]:.5f}"] + [f"{v:.6f}" for v in lead_rmse[j]]
                            + [f"{in_std[k][j]:.6f}" for k in STANDARD] + [f"{out_std[k][j]:.6f}" for k in STANDARD]
                        )
                        n_rows += 1
                done_batches += 1
                elapsed = time.perf_counter() - t0
                if bi % 5 == 0 or done_batches == 1:
                    eta = elapsed / done_batches * (total_batches - done_batches) / 60
                    print(f"[{arm}] batch {bi + 1}/{n_per_arm} | rows {n_rows} | {elapsed:.0f}s elapsed | ~{eta:.0f} min left", flush=True)
                    fh.flush()
                if float(args.max_minutes) > 0 and elapsed > 60 * float(args.max_minutes):
                    stopped = True
                    break
            if stopped:
                print(f"TIME CAP reached ({args.max_minutes} min): stopping with a PARTIAL file", flush=True)
                break
    print(f"wrote {n_rows} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
