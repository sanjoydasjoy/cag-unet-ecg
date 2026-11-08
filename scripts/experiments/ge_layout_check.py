"""Can the frozen classifier read a GE 3x4 printout? Simulated on PTB-XL validation records (no digitization involved).

A GE MAC 3x4 sheet shows each lead for 2.5 s only, and the four column groups come from different 2.5 s of the recording:
I, II, III (0-2.5 s), aVR, aVL, aVF (2.5-5 s), V1-V3 (5-7.5 s), V4-V6 (7.5-10 s). The classifier works on 2.5 s 12-lead windows,
so a sheet gives exactly one window, assembled from non-simultaneous pieces. Conditions, all on the same clean_val records:
  full_10s        the benchmark input (max over half-overlapping windows)
  one_window      one simultaneous 2.5 s window (0-2.5 s): the cost of having 2.5 s only
  ge_composite    the GE assembly: the additional cost of non-simultaneous leads
  ge_composite_lp the GE assembly after a 20 Hz low-pass (the MAC 5 prints 0.56-20 Hz)
Macro AUROC with a paired bootstrap of the difference to full_10s.

  python scripts/experiments/ge_layout_check.py --classifier ../kaggle_results/kaggle_eval_all_final/downstream/classifier.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.ecg_classifier import CLASSES, WINDOW, load_classifier, macro_auroc, superclass_matrix, to_100hz  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import apply_device_filter  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402

GROUPS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))  # lead indices per printed column, in time order


def ge_composite(x100: np.ndarray) -> np.ndarray:
    """(N, 1000, 12) -> (N, 250, 12): each lead group taken from its own 2.5 s of the recording."""
    out = np.empty((len(x100), WINDOW, 12), np.float32)
    for k, leads in enumerate(GROUPS):
        out[:, :, list(leads)] = x100[:, k * WINDOW : (k + 1) * WINDOW, list(leads)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--split", default="clean_val")
    ap.add_argument("--out", default=str(_ROOT / "digitization" / "data" / "ge_layout_check.json"))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    cfg, paths = load_config()
    dev = torch.device("cpu")
    torch.set_num_threads(2)
    clf = load_classifier(args.classifier, dev)
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    labels = superclass_matrix(meta, paths.ptbxl_scp_csv)
    df = select_split_metadata(meta, paths.splits_dir, args.split)
    ids = [int(i) for i in df.index if labels.loc[int(i)].sum() > 0]
    flt = RuntimeSettings.from_config(cfg).device_filter

    def read(i: int) -> np.ndarray:
        sig = read_clean_ecg_time_lead(record_path(df.loc[i], paths.ptbxl_root, 500), expected_fs=500)[0]
        return to_100hz(apply_device_filter(sig, 500.0, flt))

    with ThreadPoolExecutor(max_workers=2) as pool:
        x = np.stack(list(pool.map(read, ids)))
    y = labels.loc[ids].to_numpy(np.float32)
    print(f"{args.split}: {len(ids)} records", flush=True)
    sos = butter(4, 20 / 50, output="sos")
    inputs = {"full_10s": x, "one_window": x[:, :WINDOW], "ge_composite": ge_composite(x),
              "ge_composite_lp": ge_composite(sosfiltfilt(sos, x, axis=1).astype(np.float32))}
    probs = {k: np.concatenate([clf.predict_100hz(v[i : i + 128]) for i in range(0, len(v), 128)]) for k, v in inputs.items()}
    rng = np.random.default_rng(0)
    res = {"split": args.split, "n": len(ids), "classes": list(CLASSES)}
    ref = probs["full_10s"]
    for k, p in probs.items():
        auc = macro_auroc(p, y)
        diffs = []
        for _ in range(args.boot):
            b = rng.integers(0, len(y), len(y))
            diffs.append(macro_auroc(p[b], y[b]) - macro_auroc(ref[b], y[b]))
        res[k] = {"macro_auroc": round(auc, 4), "diff_to_full": round(auc - macro_auroc(ref, y), 4),
                  "diff_ci": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]}
        print(k, res[k], flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
