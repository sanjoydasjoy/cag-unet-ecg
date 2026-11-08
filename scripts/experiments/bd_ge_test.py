"""Exploratory external test on the Bangladeshi GE MAC 3x4 sheets with the GE-layout classifier (trained on PTB-XL GE assemblies,
train_downstream_classifier.py --ge-layout), scored against the machine's printed diagnosis (private/labels_machine.csv, weak reference).

Signals: Open-ECG-Digitizer output (digitization/data/signals_oed), each lead present in its own printed 2.5 s. Each column
group (I-III, aVR-aVF, V1-V3, V4-V6) is cut from its 2.5 s, gaps interpolated, device-filtered like the training data, decimated to
100 Hz and assembled into one 2.5 s 12-lead window. Repeat photos of one printout count once. Strata: all labelled sheets, and sheets
whose digitization passed the quality bar of the external report. Reference row: the same classifier on PTB-XL clean_val GE assemblies.

  python scripts/experiments/bd_ge_test.py --classifier digitization/private/ge_classifier/classifier.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.evaluation.ecg_classifier import CLASSES, fast_auroc, load_classifier, to_100hz  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.preprocess.device_filter import apply_device_filter  # noqa: E402

DIG = _ROOT / "digitization"
GROUPS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))


def assemble(s: np.ndarray, flt) -> np.ndarray | None:
    """(5000, 12) with each lead in its own 2.5 s -> (250, 12) at 100 Hz, or None when a group has too little trace."""
    out = np.zeros((250, 12), np.float32)
    t = np.arange(1250)
    for k, leads in enumerate(GROUPS):
        piece = s[k * 1250 : (k + 1) * 1250][:, list(leads)].astype(np.float64)
        for j in range(piece.shape[1]):
            g = np.isfinite(piece[:, j])
            if g.mean() < 0.5:
                return None
            piece[:, j] = np.interp(t, t[g], piece[g, j])
        out[:, list(leads)] = to_100hz(apply_device_filter(piece, 500.0, flt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out", default=str(DIG / "data" / "bd_ge_test.json"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    cfg, _paths = load_config()
    flt = RuntimeSettings.from_config(cfg).device_filter
    clf = load_classifier(args.classifier, torch.device("cpu"))
    meta = pd.read_csv(DIG / "data" / "metadata.csv", keep_default_na=False)
    ids = pd.read_csv(DIG / "private" / "id_map.csv")
    meta = meta.merge(ids[["id", "original_file", "batch"]], on=["id", "batch"])
    lab = pd.read_csv(DIG / "private" / "labels_machine.csv")
    tr = pd.read_csv(DIG / "private" / "transcription_GE.csv", keep_default_na=False)[["id", "dup_group"]]
    q = pd.read_csv(DIG / "data" / "external_quality.csv")
    q = q[q.digitizer.str.startswith("published")][["id", "usable"]]
    ge = meta[(meta.layout == "3x4+1") & ~meta.id.isin(["BDECG-0247", "BDECG-0251", "BDECG-0252", "BDECG-0254"])]
    ge = ge.merge(lab, on="id").merge(tr, on="id", how="left").merge(q, on="id", how="left")
    ge = ge[(ge.any_label == 1)]
    ge = ge[(ge.dup_group.fillna("") == "") | (ge.dup_group == ge.id)]  # one photo per printout
    xs, keep = [], []
    for rid, f in zip(ge.id, ge.original_file):
        p = DIG / "data" / "signals_oed" / f"{Path(f).stem}.npz"
        if not p.exists():
            keep.append(False)
            continue
        a = assemble(np.load(p)["signals"][:5000], flt)
        keep.append(a is not None)
        if a is not None:
            xs.append(a)
    ge = ge[np.array(keep)].reset_index(drop=True)
    x = np.stack(xs)
    probs = clf.predict_100hz(x)
    y = ge[list(CLASSES)].to_numpy()
    print(f"GE sheets scored {len(ge)} (usable {int(ge.usable.fillna(False).sum())}); positives {dict(zip(CLASSES, y.sum(0).tolist()))}")
    rng = np.random.default_rng(0)
    res = {}
    for stratum, m in (("all", np.ones(len(ge), bool)), ("usable", ge.usable.fillna(False).to_numpy(bool))):
        yy, pp = y[m], probs[m]
        cols = [c for c in range(5) if yy[:, c].sum() >= 10 and (len(yy) - yy[:, c].sum()) >= 10]
        if not cols:
            res[stratum] = {"n": int(m.sum()), "note": "too few positives"}
            continue
        auc = lambda p, yv: float(np.mean([fast_auroc(p[:, c], yv[:, c]) for c in cols]))  # noqa: E731
        boots = [auc(pp[b], yy[b]) for b in rng.integers(0, len(yy), (2000, len(yy)))]
        res[stratum] = {"n": int(m.sum()), "classes": [CLASSES[c] for c in cols], "macro_auroc": round(auc(pp, yy), 4),
                        "ci": [round(float(np.nanpercentile(boots, 2.5)), 4), round(float(np.nanpercentile(boots, 97.5)), 4)],
                        "per_class": {CLASSES[c]: round(fast_auroc(pp[:, c], yy[:, c]), 4) for c in cols},
                        "positives": {CLASSES[c]: int(yy[:, c].sum()) for c in cols}}
        print(stratum, res[stratum])
    rep = json.loads((Path(args.classifier).parent / "classifier_report.json").read_text())
    res["ptbxl_clean_val_ge_layout_reference"] = round(rep["val_macro_auroc_last_epoch"], 4)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
