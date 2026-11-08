"""Downstream evaluation: the frozen classifier's probabilities on clean, noisy-input and denoised signals.

Mode ``synthetic``: the three simulated noise arms on a clean split (clean, input and every model's output, same noisy input
for all models, identical to eval_cross_arm.py). Mode ``real``: real noisy PTB-XL records (no clean reference; input vs each
model's output). One row per (signal, record) with the five class probabilities and the PTB-XL superclass labels; analyse
with analyze_downstream.py.

  python -u scripts/experiments/eval_downstream.py --mode synthetic --split val --classifier classifier.pt \
      --runs-root /kaggle/input --require-tag _conv_ --out downstream_val.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.denoisers import collect_checkpoints, load_denoiser  # noqa: E402
from thesis_pipeline.evaluation.ecg_classifier import CLASSES, load_classifier, superclass_matrix  # noqa: E402
from thesis_pipeline.experiment.baff_batching import iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

ARMS = ("baseline", "dipole", "electrode")
SAMPLE_SEED = 20261026  # same sample of real records as eval_real_noise.py


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["synthetic", "real"], required=True)
    ap.add_argument("--split", required=True, help="synthetic: val|test; real: realnoise_dev|realnoise_test")
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--runs-root", nargs="+", required=True)
    ap.add_argument("--require-tag", default=None)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-records", type=int, default=0, help="real mode: seeded sample (0 = all)")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--crop-samples", type=int, default=0, help="Debug only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    apply_determinism(seed=int(args.base_seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    labels = superclass_matrix(meta, paths.ptbxl_scp_csv)
    df = select_split_metadata(meta, paths.splits_dir, str(args.split))
    df = df[[int(i) in labels.index and labels.loc[int(i)].sum() > 0 for i in df.index]]  # records with a diagnostic label
    if args.mode == "real" and int(args.max_records) > 0 and len(df) > int(args.max_records):
        keep = np.sort(np.random.default_rng(SAMPLE_SEED).choice(df.index.to_numpy(), int(args.max_records), replace=False))
        df = df.loc[keep]
    clf = load_classifier(args.classifier, device)
    models = [load_denoiser(ck, noise_pools_dir=paths.noise_pools_dir, device=device)
              for ck in collect_checkpoints(args.runs_root, require=args.require_tag)]
    print(f"{args.mode} {args.split}: {len(df)} labelled records | {len(models)} models", flush=True)
    graph = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

    header = ["signal", "label", "train_arm", "eval_arm", "split", "ecg_id", *[f"p_{c}" for c in CLASSES], *[f"y_{c}" for c in CLASSES]]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arms = list(args.arms) if args.mode == "synthetic" else ["real"]
    n_batches = (len(df) + int(args.batch_size) - 1) // int(args.batch_size)
    if int(args.max_batches) > 0:
        n_batches = min(n_batches, int(args.max_batches))
    total, done, rows, t0, stopped = n_batches * len(arms), 0, 0, time.perf_counter(), False

    def emit(writer, signal, label, train_arm, arm, ids, probs):
        nonlocal rows
        for j, ecg_id in enumerate(ids):
            writer.writerow([signal, label, train_arm, arm, args.split, int(ecg_id), *[f"{v:.5f}" for v in probs[j]],
                             *[int(v) for v in labels.loc[int(ecg_id)].to_numpy()]])
            rows += 1

    with out_path.open("w", newline="", encoding="utf-8") as fh, torch.no_grad():
        writer = csv.writer(fh)
        writer.writerow(header)
        for arm in arms:
            batches = iter_ordered_batches(
                df, split_name=args.split, ptbxl_root=paths.ptbxl_root, fs=500, batch_size=int(args.batch_size),
                base_seed=int(args.base_seed) if args.mode == "synthetic" else 0,
                mode="baseline" if args.mode == "real" else arm,
                stage2_config=None if args.mode == "real" else stage2_config_for(cfg, arm), max_batches=int(args.max_batches))
            for bi, batch in enumerate(batches):
                x = batch["clean_ecg"].to(device=device, dtype=torch.float32)
                if int(args.crop_samples) > 0:
                    x = x[:, : int(args.crop_samples)]
                ids = batch["ecg_ids"]
                if args.mode == "synthetic":
                    clean_mv, _s2, clean_norm, stage3, med, scale, _gt = graph._stage2_stage3(
                        clean=x, mode=arm, seed=batch_seed(batch), stage2_config=batch.get("stage2_config"),
                        noise_split=str(batch["noise_split"]), return_gt=True)
                    bs = batch_seed(batch)
                    mc_seed = int(bs[0]) if isinstance(bs, list) else int(bs)
                    emit(writer, "clean", "-", "-", arm, ids, clf.predict(clean_mv))
                    ref = clean_norm
                else:
                    _obs, stage3, med, scale = graph.prepare_real_input(x, apply_filter=True)
                    mc_seed, ref = bi, None
                emit(writer, "input", "-", "-", arm, ids, clf.predict(stage3 * scale + med))
                for m in models:
                    torch.manual_seed(mc_seed)
                    recon, _rel = m.run(stage3, ref)
                    out_mv = recon * scale + med
                    if not bool(torch.isfinite(out_mv).all().item()):
                        raise RuntimeError(f"Non-finite output: {m.name} arm={arm} batch={bi}")
                    emit(writer, m.name, m.label, m.train_arm, arm, ids, clf.predict(out_mv))
                done += 1
                elapsed = time.perf_counter() - t0
                if bi % 5 == 0 or done == 1:
                    print(f"[{arm}] batch {bi + 1}/{n_batches} | rows {rows} | {elapsed:.0f}s | ~{elapsed / done * (total - done) / 60:.0f} min left", flush=True)
                    fh.flush()
                if float(args.max_minutes) > 0 and elapsed > 60 * float(args.max_minutes):
                    stopped = True
                    break
            if stopped:
                print(f"TIME CAP reached ({args.max_minutes} min): PARTIAL file", flush=True)
                break
    print(f"wrote {rows} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
