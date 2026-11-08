"""Train the frozen downstream classifier (PTB-XL benchmark protocol, see thesis_pipeline.evaluation.ecg_classifier).

Training records: the clean_train manifest (folds 1-8, no annotated noise, at least one diagnostic superclass), device-filtered like
everything the denoisers see. The clean_val macro AUROC is logged for information only: as in the benchmark, the last-epoch weights are
kept, so nothing is selected on validation. The test splits are not read here. Writes classifier.pt and classifier_report.json.

  python -u scripts/experiments/train_downstream_classifier.py --out /kaggle/working/downstream
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.ecg_classifier import CLASSES, WINDOW, FrozenClassifier, ResNet1dWang, fast_auroc, macro_auroc, superclass_matrix, to_100hz  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import apply_device_filter  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402


def load_split(meta, labels, split, paths, device_filter, limit: int = 0, workers: int = 4):
    """Labelled records of a split -> (x (N, 1000, 12) mV at 100 Hz, device-filtered; y (N, 5))."""
    df = select_split_metadata(meta, paths.splits_dir, split)
    ids = [int(i) for i in df.index if labels.loc[int(i)].sum() > 0]
    if limit > 0:
        ids = ids[:limit]

    def read(i: int) -> np.ndarray:
        sig = read_clean_ecg_time_lead(record_path(df.loc[i], paths.ptbxl_root, 500), expected_fs=500)[0]
        return to_100hz(apply_device_filter(sig, 500.0, device_filter))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        xs = []
        for k, x in enumerate(pool.map(read, ids)):
            xs.append(x)
            if (k + 1) % 2000 == 0:
                print(f"  {split}: {k + 1}/{len(ids)} records | {time.perf_counter() - t0:.0f}s", flush=True)
    return np.stack(xs), labels.loc[ids].to_numpy(np.float32)


def augment_ge(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(B, 1000, 12) at 100 Hz -> (B, 250, 12) GE assemblies with photo-like distortions."""
    from scipy.signal import butter, sosfiltfilt

    groups = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
    b = len(x)
    out = np.empty((b, WINDOW, 12), np.float32)
    for k, leads in enumerate(groups):
        starts = np.clip(k * WINDOW + rng.integers(-20, 21, b), 0, x.shape[1] - WINDOW)
        for i in range(b):
            out[i, :, list(leads)] = x[i, starts[i]:starts[i] + WINDOW, list(leads)]
    lp = rng.random(b) < 0.5
    if lp.any():
        out[lp] = sosfiltfilt(butter(4, 20 / 50, output="sos"), out[lp], axis=1).astype(np.float32)
    out *= rng.uniform(0.8, 1.2, (b, 1, 12)).astype(np.float32)
    out += rng.normal(0, 0.05, (b, 1, 12)).astype(np.float32)
    out += (rng.normal(0, 1, out.shape) * rng.uniform(0, 0.03, (b, 1, 1))).astype(np.float32)
    return out


def augment_se12(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(B, 250, 12) windows at 100 Hz -> the same with 12x1-photo-like distortions."""
    from scipy.signal import butter, sosfiltfilt

    b, t, c = x.shape
    out = x.copy()
    shifts = rng.integers(-4, 5, (b, c))
    for i in range(b):
        for j in range(c):
            if shifts[i, j]:
                out[i, :, j] = np.roll(out[i, :, j], shifts[i, j])
    lp = rng.random(b) < 0.5
    if lp.any():
        out[lp] = sosfiltfilt(butter(4, 25 / 50, output="sos"), out[lp], axis=1).astype(np.float32)
    gaps = rng.random((b, c)) < 0.3
    for i, j in zip(*np.nonzero(gaps)):
        n = int(rng.integers(2, 21))
        a = int(rng.integers(1, t - n - 1))
        out[i, a:a + n, j] = np.linspace(out[i, a - 1, j], out[i, a + n, j], n + 2)[1:-1]
    out *= rng.uniform(0.8, 1.2, (b, 1, c)).astype(np.float32)
    out += rng.normal(0, 0.05, (b, 1, c)).astype(np.float32)
    out += (rng.normal(0, 1, out.shape) * rng.uniform(0, 0.03, (b, 1, 1))).astype(np.float32)
    return out.astype(np.float32)


def predict_all(clf: FrozenClassifier, x: np.ndarray, batch: int = 64) -> np.ndarray:
    return np.concatenate([clf.predict_100hz(x[i:i + batch]) for i in range(0, len(x), batch)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Debug: records per split")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lead-blank", action="store_true", help="with --se12-augment: random lead blanking (final SE-12 attempt)")
    ap.add_argument("--se12-augment", action="store_true", help="12x1 photo-like training augmentation")
    ap.add_argument("--ge-augment", action="store_true", help="with --ge-layout: photo-like training augmentation")
    ap.add_argument("--ge-layout", action="store_true", help="train and validate on GE 3x4 assemblies (each lead group from its own 2.5 s)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg, paths = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() and args.device in ("auto", "cuda") else "cpu")
    device_filter = RuntimeSettings.from_config(cfg).device_filter
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    labels = superclass_matrix(meta, paths.ptbxl_scp_csv)
    print("reading clean_train and clean_val ...", flush=True)
    xtr, ytr = load_split(meta, labels, "clean_train", paths, device_filter, args.limit)
    xva, yva = load_split(meta, labels, "clean_val", paths, device_filter, args.limit)
    if args.ge_layout:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ge_layout_check import ge_composite

        xva = ge_composite(xva)
        xtr_full = xtr if args.ge_augment else None
        xtr = ge_composite(xtr)
    mean, std = float(xtr.mean()), float(xtr.std())
    print(f"train {xtr.shape}, positives {dict(zip(CLASSES, ytr.sum(0).astype(int).tolist()))} | val {xva.shape} | global mean {mean:.5f} std {std:.5f}", flush=True)

    model = ResNet1dWang().to(device)
    clf = FrozenClassifier(model, mean, std, device)
    print(f"classifier parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(xtr) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history, t0 = [], time.perf_counter()
    # resumable: the full training state is saved after every epoch; a restart continues exactly where it stopped
    state_path, start = out / "train_state.pt", 0
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"])
        history, start = st["history"], st["epoch"]
        print(f"resumed after epoch {start}", flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        perm, total = rng.permutation(len(xtr)), 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            starts = rng.integers(0, xtr.shape[1] - WINDOW + 1, len(idx))  # one random 2.5 s window per record
            if args.se12_augment:
                xb = augment_se12(np.stack([xtr[j, s:s + WINDOW] for j, s in zip(idx, starts)]), rng)
                if args.lead_blank:
                    u = rng.random(len(xb))
                    xb[u < 0.3, :, :6] = 0.0
                    for i in np.nonzero((u >= 0.3) & (u < 0.6))[0]:
                        xb[i, :, rng.choice(12, int(rng.integers(1, 4)), replace=False)] = 0.0
            elif args.ge_layout and args.ge_augment:
                xb = augment_ge(xtr_full[idx], rng)
            else:
                xb = np.stack([xtr[j, s:s + WINDOW] for j, s in zip(idx, starts)])
            loss = loss_fn(model(clf.standardize(xb)), torch.from_numpy(ytr[idx]).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        model.eval()
        auc = macro_auroc(predict_all(clf, xva), yva)
        history.append({"epoch": epoch + 1, "train_loss": total / len(xtr), "val_macro_auroc": auc})
        print(f"epoch {epoch + 1}/{args.epochs} | train loss {total / len(xtr):.4f} | clean_val macro AUROC {auc:.4f} (not used for selection) | {time.perf_counter() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "history": history, "epoch": epoch + 1}, str(state_path) + ".tmp")
        os.replace(str(state_path) + ".tmp", state_path)  # atomic: a crash while saving never leaves a broken file
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "classes": list(CLASSES), "epochs": args.epochs, "seed": args.seed}, out / "classifier.pt")
    probs = predict_all(clf, xva)
    report = {"classes": list(CLASSES), "val_macro_auroc_last_epoch": macro_auroc(probs, yva),
              "val_per_class_auroc": {c: fast_auroc(probs[:, k], yva[:, k]) for k, c in enumerate(CLASSES)},
              "reference": "Strodthoff et al. 2021, resnet1d_wang, superdiagnostic, all fold-10 records, 100 Hz: 0.930",
              "history": history, "n_train": int(len(xtr)), "n_val": int(len(xva)), "seed": args.seed}
    (out / "classifier_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"last-epoch clean_val macro AUROC {report['val_macro_auroc_last_epoch']:.4f} -> {out / 'classifier.pt'}", flush=True)


if __name__ == "__main__":
    main()
