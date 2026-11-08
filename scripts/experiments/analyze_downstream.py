"""Downstream report: does denoising bring the classifier's AUROC back towards the clean-signal AUROC?

Input: the CSV of eval_downstream.py. Per evaluation arm (simulated noise: baseline = additive, dipole, electrode; or real
noise) it gives the macro AUROC (mean over the five PTB-XL superclasses) of
  clean   the classifier on the clean signal (synthetic arms only; the ceiling)
  input   the classifier on the noisy input (the floor)
  models  the classifier on each model's output; models with several seeds are averaged over the seeds' AUROCs
with 95 % paired bootstrap intervals over records, the gain over the input, the share of the clean-to-input gap that is
recovered, and paired differences between models (same bootstrap records, so the intervals are paired).

  python scripts/experiments/analyze_downstream.py --csv downstream_val.csv --out report_downstream.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.evaluation.ecg_classifier import CLASSES, fast_auroc, fmax, macro_auroc  # noqa: E402

N_BOOT = 1000
COMPARISONS = (("m2_rel", "m0"), ("m2_rel", "m1_rel"), ("m2_rel", "unet12"), ("m0", "unet12"), ("m2_rel", "cbam_dae"))


def seed_of(name: str) -> str:
    tail = name.rsplit("_", 1)[-1]
    return tail if len(tail) > 1 and tail[0] == "s" and tail[1:].isdigit() else ""


def build_groups(sub: pd.DataFrame) -> tuple[dict[str, list[np.ndarray]], np.ndarray]:
    """Probability matrices (N, 5) per group (seeds listed separately) aligned on the common records, and the label matrix."""
    px, yx = [f"p_{c}" for c in CLASSES], [f"y_{c}" for c in CLASSES]
    ids = None
    for _, g in sub.groupby("signal"):
        s = set(g["ecg_id"])
        ids = s if ids is None else ids & s
    ids = sorted(ids)
    groups: dict[str, list[np.ndarray]] = {}
    labels = None
    for sig, g in sub.groupby("signal"):
        g = g.drop_duplicates("ecg_id").set_index("ecg_id").loc[ids]
        if labels is None:
            labels = g[yx].to_numpy()
        if sig in ("clean", "input"):
            key = sig
        else:
            key = f"{g['label'].iloc[0]}, trained on {g['train_arm'].iloc[0]}"
        groups.setdefault(key, []).append(g[px].to_numpy())
    return groups, labels


def bootstrap(groups: dict[str, list[np.ndarray]], labels: np.ndarray, rng: np.random.Generator) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys = list(groups)

    def stat(idx: np.ndarray) -> np.ndarray:
        return np.array([np.mean([macro_auroc(p[idx], labels[idx]) for p in groups[k]]) for k in keys])

    point = stat(np.arange(len(labels)))
    boots = np.empty((N_BOOT, len(keys)))
    present = labels.sum(axis=0) > 0  # a class without positives in the whole set can never be redrawn into a sample
    for b in range(N_BOOT):
        idx = rng.integers(0, len(labels), len(labels))
        while labels[idx][:, present].sum(axis=0).min() == 0:  # the benchmark's rule: redraw samples with a class without positives
            idx = rng.integers(0, len(labels), len(labels))
        boots[b] = stat(idx)
    return keys, point, boots


def ci(x: np.ndarray, digits: int = 4) -> str:
    return f"[{np.nanpercentile(x, 2.5):.{digits}f}, {np.nanpercentile(x, 97.5):.{digits}f}]"


def arm_report(sub: pd.DataFrame, arm: str, rng: np.random.Generator) -> str:
    groups, labels = build_groups(sub)
    keys, point, boots = bootstrap(groups, labels, rng)
    pos = {k: i for i, k in enumerate(keys)}
    has_clean = "clean" in pos
    out = [f"### Arm `{arm}` ({len(labels)} labelled records)", ""]
    rows = ["| signal | seeds | macro AUROC [95 % CI] | gain over input [95 % CI] | recovered share of clean-input gap | Fmax |", "|---|---|---|---|---|---|"]
    order = [k for k in ("clean", "input") if k in pos] + sorted(k for k in keys if k not in ("clean", "input"))
    for k in order:
        i = pos[k]
        gain, share = "-", "-"
        if k not in ("clean", "input"):
            d = boots[:, i] - boots[:, pos["input"]]
            gain = f"{point[i] - point[pos['input']]:+.4f} {ci(d)}"
            if has_clean:
                gap = boots[:, pos["clean"]] - boots[:, pos["input"]]
                if np.nanpercentile(gap, 2.5) > 0.01:  # the ratio is meaningless when the noise barely hurts the classifier
                    share = f"{(point[i] - point[pos['input']]) / (point[pos['clean']] - point[pos['input']]):.2f} {ci(d / gap, 2)}"
                else:
                    share = "n/a (noise does not clearly lower the AUROC)"
        rows.append(f"| {k} | {len(groups[k]) if k not in ('clean', 'input') else '-'} | {point[i]:.4f} {ci(boots[:, i])} | {gain} | {share} | {np.mean([fmax(p, labels) for p in groups[k]]):.3f} |")
    out += rows + [""]
    head = "| signal | " + " | ".join(CLASSES) + " |"
    per_class = [head, "|" + "---|" * (len(CLASSES) + 1)]
    for k in order:
        vals = [np.mean([fast_auroc(p[:, c], labels[:, c]) for p in groups[k]]) for c in range(len(CLASSES))]
        per_class.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    out += ["Per-class AUROC (point estimates):", "", *per_class, ""]
    prow = ["| comparison (same training noise) | AUROC difference [95 % CI] |", "|---|---|"]
    for a, b in COMPARISONS:
        for ka in [k for k in keys if k.startswith(a + ", ")]:
            arm_tag = ka.split("trained on ")[1]
            kb = f"{b}, trained on {arm_tag}"
            if kb in pos:
                d = boots[:, pos[ka]] - boots[:, pos[kb]]
                prow.append(f"| {a} - {b}, both trained on {arm_tag} | {point[pos[ka]] - point[pos[kb]]:+.4f} {ci(d)} |")
    if len(prow) > 2:
        out += ["Paired differences (positive = the first keeps more diagnostic information):", ""] + prow + [""]
    return "\n".join(out)


def h4_table(df: pd.DataFrame, rng: np.random.Generator) -> str:
    """H4a-c of docs/CONFIRMATORY_PLAN.md (R3 = label m2_rel, trained on electrode noise)."""
    r3, r0, un = "m2_rel, trained on electrode", "m0, trained on electrode", "unet12, trained on electrode"
    rows = ["| id | quantity | estimate [95 % CI] | verdict |", "|---|---|---|---|"]
    for hid, arm, a, b, kind in (("H4a", "electrode", r3, "input", "test"), ("H4b", "real", r3, "input", "est"),
                                 ("H4c", "electrode", r3, r0, "est"), ("H4c", "electrode", r3, un, "est")):
        sub = df[df["eval_arm"] == arm]
        if sub.empty:
            continue
        groups, labels = build_groups(sub)
        if a not in groups or b not in groups:
            continue
        keys, point, boots = bootstrap(groups, labels, rng)
        ia, ib = keys.index(a), keys.index(b)
        d = boots[:, ia] - boots[:, ib]
        verdict = "estimation only" if kind == "est" else ("SUPPORTED" if np.nanpercentile(d, 2.5) > 0 else "not shown")
        rows.append(f"| {hid} | macro AUROC, {a} minus {b}, {arm} arm | {point[ia] - point[ib]:+.4f} {ci(d)} | {verdict} |")
    return "\n".join(["## Confirmatory (docs/CONFIRMATORY_PLAN.md)", "", *rows, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    parts = ["# Downstream classification (frozen classifier trained on clean PTB-XL only)", "",
             "Macro AUROC over the five diagnostic superclasses (CD, HYP, MI, NORM, STTC). Higher is better. Models with several "
             "seeds are the mean of the per-seed AUROCs; all intervals are paired bootstrap intervals over records.", ""]
    for arm in sorted(df["eval_arm"].unique()):
        parts.append(arm_report(df[df["eval_arm"] == arm], arm, rng))
    parts.append(h4_table(df, rng))
    Path(args.out).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
