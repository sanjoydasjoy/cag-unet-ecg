"""analyze_extra: robust per-record comparison, real-noise paired differences, within-record reliability AUROC."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import analyze_extra as ax  # noqa: E402

LEADS = ax.LEADS


def _cross(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ids = np.arange(n)
    sev = rng.uniform(0, 1, n)
    base = 0.02 + 0.03 * sev
    rows = []
    for ck, label, scale in (("m0_el", "m0", 1.0), ("m2_el", "m2_rel", 0.9), ("u_el", "unet12", 1.2)):
        out = base * scale * rng.uniform(0.95, 1.05, n)
        rows.append(pd.DataFrame({"checkpoint": ck, "label": label, "train_arm": "electrode", "eval_arm": "electrode", "ecg_id": ids,
                                  "out_rmse_mv": out, "in_rmse_mv": base * 3, "sev_mean": sev}))
    return pd.concat(rows, ignore_index=True)


def _real(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    ids = np.arange(n)
    rows = []
    for ck, label, arm, ratio in (("input", "input", "-", 1.0), ("u_add", "unet12", "baseline", 0.99), ("u_el", "unet12", "electrode", 0.95)):
        d = {"checkpoint": ck, "label": label, "train_arm": arm, "ecg_id": ids, "beat_residual_mv": 0.05 * ratio * np.ones(n),
             "lead_consistency_mv": 0.0003, "qrs_amp_ratio": 1.0, "labels_resolved": 1}
        for l in LEADS:
            d[f"rel_{l}"] = np.nan
            d[f"noisy_{l}"] = 0
        rows.append(pd.DataFrame(d))
    rel = rows[-1].copy()
    rel["checkpoint"], rel["label"] = "m2_rel_el", "m2_rel"
    for i in range(n):  # noisy leads get higher reliability scores inside each record, but records differ in offset
        offset = rng.uniform(0, 1)
        noisy = rng.integers(0, 2, len(LEADS))
        noisy[0], noisy[1] = 1, 0
        for l, y in zip(LEADS, noisy):
            rel.loc[i, f"noisy_{l}"] = int(y)
            rel.loc[i, f"rel_{l}"] = offset + 0.1 * y
    return pd.concat([*rows, rel], ignore_index=True)


class AnalyzeExtraTest(unittest.TestCase):
    def test_auroc_known_values(self) -> None:
        self.assertAlmostEqual(ax.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])), 1.0)
        self.assertAlmostEqual(ax.auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])), 0.0)
        self.assertAlmostEqual(ax.auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])), 0.5)

    def test_in_domain_ratio_and_winrate(self) -> None:
        text = ax.in_domain(_cross(), np.random.default_rng(0))
        line = next(l for l in text.splitlines() if l.startswith("| m2_el"))
        self.assertIn("0.9", line.split("|")[7])  # mean ratio vs R0 close to 0.9
        self.assertTrue(line.strip().endswith("1.00 |"))  # better than R0 on every record
        self.assertIn("Q4 severe", text)

    def test_real_noise_paired_and_reliability(self) -> None:
        text = ax.real_noise(_real(), np.random.default_rng(0))
        self.assertIn("unet12: electrode - additive | -0.0400", text.replace("  ", " "))
        self.assertIn("within-record", text)
        row = next(l for l in text.splitlines() if "within-record" in l)
        self.assertIn("1.000", row.split("within-record")[1][:20])  # the within-record ranking is perfect by construction
        pooled = float(row.split("pooled AUROC")[1].split()[0])
        self.assertLess(pooled, 0.75)  # pooled AUROC is diluted by the per-record offset

    def test_cli_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            c, r, o = Path(t) / "c.csv", Path(t) / "r.csv", Path(t) / "o.md"
            _cross().to_csv(c, index=False)
            _real().to_csv(r, index=False)
            sys.argv = ["x", "--cross", str(c), "--real", str(r), "--out", str(o)]
            ax.main()
            self.assertIn("Extra analyses", o.read_text(encoding="utf-8"))

    def test_seed_tag_and_pooling(self) -> None:
        self.assertEqual(ax.seed_of("m2_rel_electrode_u1_w128_conv_s2"), "s2")
        self.assertEqual(ax.seed_of("unet12_baseline_conv"), "")
        cross = pd.concat([_cross().assign(checkpoint=lambda d, s=s: d["checkpoint"] + f"_conv_s{s}") for s in (0, 1)], ignore_index=True)
        pooled = ax.pool_seeds(cross, ["label", "train_arm", "eval_arm", "ecg_id"])
        self.assertEqual(len(pooled), 3 * 200)  # three models x records, seeds merged
        self.assertEqual(set(pooled["checkpoint"]), {"m0|electrode|seed-mean", "m2_rel|electrode|seed-mean", "unet12|electrode|seed-mean"})
        text = ax.in_domain(pooled, np.random.default_rng(0))
        self.assertIn("m2_rel|electrode|seed-mean", text)

    def test_confirmatory_table_and_holm(self) -> None:
        self.assertEqual(ax.holm_reject([0.001, 0.2, 0.01]), [True, False, True])
        self.assertEqual(ax.holm_reject([0.02, 0.02]), [False, False])  # 0.02 > 0.025 / 2
        text = ax.confirmatory(_cross(), _real(), np.random.default_rng(0))
        for hid in ("H1a", "H1b", "H2a", "H3"):
            self.assertIn(hid, text)
        row = [ln for ln in text.splitlines() if ln.startswith("| H1a")][0]
        self.assertIn("SUPPORTED", row)  # m2_rel errors are 0.9x of m0 in the synthetic data
        h2c = [ln for ln in text.splitlines() if ln.startswith("| H2a")][0]
        self.assertIn("SUPPORTED", h2c)  # electrode-trained U-Net removes more beat noise (ratio 0.95 vs 0.99)


if __name__ == "__main__":
    unittest.main()
