"""Downstream classifier module and report: shapes, labels, AUROC, paired bootstrap report on synthetic probabilities."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))

import analyze_downstream as ad  # noqa: E402
from thesis_pipeline.evaluation import ecg_classifier as ec  # noqa: E402


class ClassifierTest(unittest.TestCase):
    def test_decimation_shape_and_antialiasing(self) -> None:
        t = np.arange(5000) / 500.0
        slow = np.sin(2 * np.pi * 5 * t)[None, :, None].repeat(12, axis=2)
        fast = np.sin(2 * np.pi * 120 * t)[None, :, None].repeat(12, axis=2)  # above the 50 Hz Nyquist frequency of 100 Hz
        self.assertEqual(ec.to_100hz(slow).shape, (1, 1000, 12))
        self.assertGreater(ec.to_100hz(slow)[0, 100:900].std(), 0.65)
        self.assertLess(ec.to_100hz(fast)[0, 100:900].std(), 0.02)

    def test_architecture_matches_the_benchmark_and_windows_are_aggregated(self) -> None:
        model = ec.ResNet1dWang()
        self.assertEqual(model.stem[0].out_channels, 128)
        self.assertEqual(model.stem[0].kernel_size, (7,))
        self.assertEqual(len(model.blocks), 3)
        self.assertEqual(model.head[2].in_features, 256)
        clf = ec.FrozenClassifier(model, 0.0, 1.0, torch.device("cpu"))
        x = torch.randn(3, 5000, 12)
        p = clf.predict(x)
        self.assertEqual(p.shape, (3, 5))
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        windows = clf.standardize(ec.to_100hz(x.numpy())).unfold(2, ec.WINDOW, ec.STRIDE)
        self.assertEqual(windows.shape[2], 7)  # half-overlapping 2.5 s windows in 10 s

    def test_fmax(self) -> None:
        y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        self.assertAlmostEqual(ec.fmax(y[:3].astype(float), y[:3]), 1.0)
        self.assertLess(ec.fmax(1 - y[:3].astype(float), y[:3]), 1.0)

    def test_auroc_known_values(self) -> None:
        self.assertAlmostEqual(ec.fast_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])), 1.0)
        self.assertAlmostEqual(ec.fast_auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])), 0.0)
        self.assertTrue(np.isnan(ec.fast_auroc(np.array([0.1, 0.2]), np.array([1, 1]))))

    def test_superclass_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            scp = Path(d) / "scp.csv"
            pd.DataFrame({"diagnostic": [1, 1, 0], "diagnostic_class": ["NORM", "MI", ""]}, index=["NORM", "IMI", "SR"]).to_csv(scp)
            meta = pd.DataFrame({"scp_codes": ["{'NORM': 100.0, 'SR': 0.0}", "{'IMI': 80.0}", "{'SR': 0.0}"]}, index=[1, 2, 3])
            m = ec.superclass_matrix(meta, scp)
            self.assertEqual(m.loc[1, "NORM"], 1)
            self.assertEqual(m.loc[2, "MI"], 1)
            self.assertEqual(int(m.loc[3].sum()), 0)


def _csv(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = (rng.random((n, 5)) < 0.3).astype(int)
    ids = np.arange(n)

    def rows(signal, label, arm, noise):
        p = np.clip(0.5 + (y - 0.5) * (1 - noise) + rng.normal(0, 0.15, y.shape), 0, 1)
        d = pd.DataFrame(p, columns=[f"p_{c}" for c in ec.CLASSES])
        for i, c in enumerate(ec.CLASSES):
            d[f"y_{c}"] = y[:, i]
        d.insert(0, "ecg_id", ids)
        d.insert(0, "split", "val")
        d.insert(0, "eval_arm", "electrode")
        d.insert(0, "train_arm", arm)
        d.insert(0, "label", label)
        d.insert(0, "signal", signal)
        return d

    return pd.concat([rows("clean", "-", "-", 0.0), rows("input", "-", "-", 0.8), rows("m0_electrode_conv_s0", "m0", "electrode", 0.5),
                      rows("m0_electrode_conv_s1", "m0", "electrode", 0.5), rows("m2_rel_electrode_conv_s0", "m2_rel", "electrode", 0.3)],
                     ignore_index=True)


class ReportTest(unittest.TestCase):
    def test_report_orders_models_and_pools_seeds(self) -> None:
        df = _csv()
        groups, labels = ad.build_groups(df)
        self.assertEqual(len(groups["m0, trained on electrode"]), 2)  # two seeds pooled in one row
        self.assertEqual(labels.shape, (400, 5))
        text = ad.arm_report(df, "electrode", np.random.default_rng(0))
        self.assertIn("m2_rel, trained on electrode", text)
        self.assertIn("m2_rel - m0, both trained on electrode", text)
        # the better denoiser must have the higher AUROC point estimate
        gp = {k: np.mean([ad.macro_auroc(p, labels) for p in v]) for k, v in groups.items()}
        self.assertGreater(gp["clean"], gp["m2_rel, trained on electrode"])
        self.assertGreater(gp["m2_rel, trained on electrode"], gp["m0, trained on electrode"])
        self.assertGreater(gp["m0, trained on electrode"], gp["input"])

    def test_h4_table_verdicts(self) -> None:
        df = _csv()
        df.loc[df["signal"].str.startswith("m2_rel"), "train_arm"] = "electrode"
        text = ad.h4_table(df, np.random.default_rng(0))
        self.assertIn("H4a", text)
        self.assertIn("SUPPORTED", [ln for ln in text.splitlines() if ln.startswith("| H4a")][0])


if __name__ == "__main__":
    unittest.main()
