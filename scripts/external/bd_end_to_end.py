"""Exploratory end-to-end test on the Bangladeshi EDAN SE-12 sheets: phone photo -> digitized 12-lead -> (denoised) -> frozen classifier,
scored against the machine's printed diagnosis (private/labels_machine.csv; device-algorithm labels, a weak reference).

Signals: digitization/data/signals_se12_v2 (limb gaps filled from the other limb leads); remaining gaps are linearly
interpolated, a lead with no trace is set to 0. Same path as the real-noise evaluation: device filter + stage-3 normalization
(prepare_real_input), then each denoiser, then the classifier. Denoisers: electrode-trained R3 (m2_rel), R0 (m0), U-Net, seed 0.
Classes scored: those with >= 10 positives. Paired bootstrap (2,000, seed 0) of denoised minus input. Strata: all labelled sheets,
and sheets whose digitization passed the quality bar. Labelled exploratory; decided after the test evaluation.

  python scripts/external/bd_end_to_end.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from cagunet.config import load_config  # noqa: E402
from cagunet.evaluation.denoisers import load_denoiser  # noqa: E402
from cagunet.evaluation.ecg_classifier import CLASSES, fast_auroc, load_classifier  # noqa: E402
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from cagunet.pipeline.runtime_settings import RuntimeSettings  # noqa: E402

DIG = _ROOT / "digitization"
CKPT = _ROOT / "checkpoints" / "runs"
MODELS = {"R3": "m2_rel_electrode_u1_w128_conv_s0", "R0": "m0_electrode_u1_w128_conv_s0", "U-Net": "unet12_electrode_conv_s0"}


def fill(s: np.ndarray) -> np.ndarray:
    s = s.copy()
    t = np.arange(len(s))
    for j in range(s.shape[1]):
        g = np.isfinite(s[:, j])
        s[:, j] = np.interp(t, t[g], s[g, j]) if g.sum() >= 2 else 0.0
    return s


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default=str(_ROOT / "checkpoints" / "downstream" / "classifier.pt"))
    ap.add_argument("--blank", action="store_true", help="pre-declared lead-quality blanking (final SE-12 attempt)")
    ap.add_argument("--out", default=str(DIG / "data" / "bd_end_to_end.json"))
    ap.add_argument("--exclude", nargs="*", default=[], help="sheet ids left out (repeat photograph, digitizer-tuning sheet)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    cfg, paths = load_config()
    dev = torch.device("cpu")
    rep = pd.read_csv(DIG / "data" / "digitize_report_se12_v2.csv")
    ids = pd.read_csv(DIG / "private" / "id_map.csv")
    ids["file"] = [("old_" if b == "old" and (DIG / "data" / "signals" / f"old_{Path(f).stem}.npz").exists() else "") + Path(f).stem
                   for f, b in zip(ids.original_file, ids.batch)]
    lab = pd.read_csv(DIG / "private" / "labels_machine.csv")
    m = rep.merge(ids[["id", "file"]], on="file").merge(lab, on="id")
    m = m[(m.any_label == 1) & ~m.id.isin(args.exclude)].reset_index(drop=True)
    m["usable"] = (m.coverage >= 0.9) & (m.einthoven_corr >= 0.5)
    x = np.stack([fill(np.load(DIG / "data" / "signals_se12_v2" / f"{f}.npz")["signals"][:5000].astype(np.float64)) for f in m.file])
    blank = np.zeros((len(m), 12), bool)
    if args.blank:
        for k, f in enumerate(m.file):
            z = np.load(DIG / "data" / "signals_se12_v2" / f"{f}.npz")
            traced = np.isfinite(z["traced"][:5000]).mean(0) if "traced" in z.files else np.ones(12)
            blank[k] = traced < 0.8
            if not (m.einthoven_corr.iloc[k] >= 0.7):
                blank[k, :6] = True
        print(f"blanked leads per sheet: mean {blank.sum(1).mean():.2f}; sheets with limb leads blanked {int(blank[:, :6].all(1).sum())}", flush=True)
    bmask = torch.from_numpy(~blank).float()[:, None, :]
    y = m[list(CLASSES)].to_numpy()
    print(f"sheets {len(m)} (usable {int(m.usable.sum())}); positives {dict(zip(CLASSES, y.sum(0).tolist()))}", flush=True)

    clf = load_classifier(args.classifier, dev)
    graph = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=dev, model_variant="m0",
                                            settings=RuntimeSettings.from_config(cfg))
    dens = {k: load_denoiser(CKPT / v / "best_model.pt", noise_pools_dir=paths.noise_pools_dir, device=dev) for k, v in MODELS.items()}
    probs = {k: [] for k in ["input", *dens]}
    with torch.no_grad():
        for i in range(0, len(x), 8):
            xb = torch.from_numpy(x[i : i + 8]).float()
            _obs, stage3, med, scale = graph.prepare_real_input(xb, apply_filter=True)
            bm = bmask[i : i + 8]
            probs["input"].append(clf.predict((stage3 * scale + med) * bm))
            for k, d in dens.items():
                torch.manual_seed(i)
                recon, _ = d.run(stage3, None)
                probs[k].append(clf.predict((recon * scale + med) * bm))
            print(f"  {i + len(xb)}/{len(x)}", flush=True)
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    scored = [c for k, c in enumerate(CLASSES) if y[:, k].sum() >= 10 and (len(y) - y[:, k].sum()) >= 10]
    cols = [CLASSES.index(c) for c in scored]
    rng = np.random.default_rng(0)
    res = {"scored_classes": scored, "strata": {}}
    for stratum, keep in (("all", np.ones(len(m), bool)), ("usable", m.usable.to_numpy())):
        yy = y[keep]
        if any(yy[:, c].sum() < 5 or (len(yy) - yy[:, c].sum()) < 5 for c in cols):
            res["strata"][stratum] = {"n": int(keep.sum()), "note": "too few positives or negatives"}
            continue
        out = {"n": int(keep.sum())}
        auc = lambda p, yv: float(np.mean([fast_auroc(p[:, c], yv[:, c]) for c in cols]))  # noqa: E731
        boots = rng.integers(0, len(yy), (2000, len(yy)))
        for k, p in probs.items():
            pk = p[keep]
            row = {"macro_auroc": round(auc(pk, yy), 4), "per_class": {CLASSES[c]: round(fast_auroc(pk[:, c], yy[:, c]), 4) for c in cols}}
            if k != "input":
                pi = probs["input"][keep]
                diffs = [auc(pk[b], yy[b]) - auc(pi[b], yy[b]) for b in boots]
                row["minus_input"] = round(row["macro_auroc"] - auc(pi, yy), 4)
                row["ci"] = [round(float(np.nanpercentile(diffs, 2.5)), 4), round(float(np.nanpercentile(diffs, 97.5)), 4)]
            out[k] = row
            print(stratum, k, row, flush=True)
        res["strata"][stratum] = out
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
