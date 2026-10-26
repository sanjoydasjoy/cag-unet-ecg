"""Real-noise evaluation: every checkpoint on REAL noisy PTB-XL recordings (no clean reference exists).

Per record and model it writes the reference-free metrics of thesis_pipeline.evaluation.real_noise_metrics for the
output and once for the device-filtered input ("input"), the per-lead mean reliability of models with a reliability
head, and the PTB-XL per-lead noise annotations (for reliability-vs-annotation AUROC). Analyse with
analyze_real_noise.py (adds the PTB-XL+ 12SL interval comparison).

Default split ``realnoise_dev`` with a fixed seeded sample; ``realnoise_test`` is reserved for the final report.

Example (Kaggle):
  python -u scripts/experiments/eval_real_noise.py --runs-root /kaggle/input/ckpts --max-records 1000 \
      --out /kaggle/working/eval/real_dev.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
from thesis_pipeline.data.ptbxl_noise_annotations import LEAD_NAMES, build_noise_label_table  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.denoisers import collect_checkpoints, load_denoiser  # noqa: E402
from thesis_pipeline.evaluation.real_noise_metrics import _worker  # noqa: E402
from thesis_pipeline.experiment.baff_batching import iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402

METRICS = ("lead_consistency_mv", "beat_residual_mv", "qrs_amp_ratio", "qrs_ms", "qt_ms", "pr_ms")
SAMPLE_SEED = 20261026


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", nargs="+", required=True)
    ap.add_argument("--split", choices=["realnoise_dev", "realnoise_test"], default="realnoise_dev")
    ap.add_argument("--max-records", type=int, default=1000, help="Seeded random sample (0 = all records)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0, help="CPU processes for the metrics (0 = CPU count)")
    ap.add_argument("--no-intervals", action="store_true", help="Skip the neurokit2 interval measurement")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--require-tag", default=None, help="Only runs whose folder name contains this tag (e.g. _conv_)")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--crop-samples", type=int, default=0, help="Debug only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    apply_determinism(seed=0, deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    df = select_split_metadata(meta, paths.splits_dir, args.split)
    if int(args.max_records) > 0 and len(df) > int(args.max_records):
        keep = np.sort(np.random.default_rng(SAMPLE_SEED).choice(df.index.to_numpy(), int(args.max_records), replace=False))
        df = df.loc[keep]
    labels = build_noise_label_table(meta.loc[df.index])  # indexed by ecg_id
    models = [load_denoiser(ck, noise_pools_dir=paths.noise_pools_dir, device=device)
              for ck in collect_checkpoints(args.runs_root, require=args.require_tag)]
    print(f"{args.split}: {len(df)} records | {len(models)} models: {[(m.name, m.label, m.train_arm) for m in models]}", flush=True)
    graph = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))
    fs = 500.0
    with_iv = not args.no_intervals
    workers = int(args.workers) or (os.cpu_count() or 1)

    header = ["checkpoint", "label", "kind", "train_arm", "split", "ecg_id", *METRICS,
              *[f"rel_{n}" for n in LEAD_NAMES], *[f"noisy_{n}" for n in LEAD_NAMES], "labels_resolved"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_batches = (len(df) + args.batch_size - 1) // args.batch_size
    t0, rows = time.perf_counter(), 0
    with out_path.open("w", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=workers) as pool, torch.no_grad():
        writer = csv.writer(fh)
        writer.writerow(header)
        batches = iter_ordered_batches(df, split_name=args.split, ptbxl_root=paths.ptbxl_root, fs=500,
                                       batch_size=int(args.batch_size), base_seed=0, mode="baseline", stage2_config=None)
        for bi, batch in enumerate(batches):
            observed = batch["clean_ecg"].to(device=device, dtype=torch.float32)  # real noisy recording
            if int(args.crop_samples) > 0:
                observed = observed[:, : int(args.crop_samples)]
            _obs_mv, stage3, med, scale = graph.prepare_real_input(observed, apply_filter=True)
            input_mv = (stage3 * scale + med).cpu().numpy()
            signals = [("input", None, input_mv, None)]
            for m in models:
                torch.manual_seed(bi)
                recon, rel = m.run(stage3, None)
                out_mv = (recon * scale + med).cpu().numpy()
                if not np.isfinite(out_mv).all():
                    raise RuntimeError(f"Non-finite output: {m.name} batch {bi}")
                rel_np = None if rel is None else rel.float().mean(dim=1).cpu().numpy()  # (B, 12) mean over time
                signals.append((m.name, m, out_mv, rel_np))
            jobs = [(sig[j], input_mv[j], fs, with_iv) for (_n, _m, sig, _r) in signals for j in range(sig.shape[0])]
            results = list(pool.map(_worker, jobs, chunksize=4))
            k = 0
            for name, m, sig, rel_np in signals:
                for j, ecg_id in enumerate(batch["ecg_ids"]):
                    met = results[k]
                    k += 1
                    lab = labels.loc[int(ecg_id)]
                    writer.writerow(
                        [name, "input" if m is None else m.label, "input" if m is None else m.kind,
                         "-" if m is None else m.train_arm, args.split, int(ecg_id),
                         *[f"{met.get(x, float('nan')):.5f}" for x in METRICS],
                         *([f"{v:.5f}" for v in rel_np[j]] if rel_np is not None else [""] * 12),
                         *[int(bool(lab[f"any_noise_{n}"])) for n in LEAD_NAMES], int(bool(lab["lead_labels_resolved"]))]
                    )
                    rows += 1
            elapsed = time.perf_counter() - t0
            if bi % 5 == 0:
                eta = elapsed / (bi + 1) * (n_batches - bi - 1) / 60
                print(f"batch {bi + 1}/{n_batches} | rows {rows} | {elapsed:.0f}s | ~{eta:.0f} min left", flush=True)
                fh.flush()
            if float(args.max_minutes) > 0 and elapsed > 60 * float(args.max_minutes):
                print(f"TIME CAP reached ({args.max_minutes} min): PARTIAL file", flush=True)
                break
    print(f"wrote {rows} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
