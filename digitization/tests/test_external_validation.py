"""Agreement statistics of the external cohort analysis: ICC(A,1) and Bland-Altman against known cases."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import external_validation as ev  # noqa: E402


class AgreementTest(unittest.TestCase):
    def test_icc_perfect_and_constant_bias(self) -> None:
        x = np.arange(40, dtype=float)
        self.assertAlmostEqual(ev.icc_a1(x, x), 1.0)
        # absolute agreement is penalised by a constant offset, consistency would not be
        self.assertLess(ev.icc_a1(x, x + 10), 0.95)
        self.assertGreater(ev.icc_a1(x, x + 10), 0.5)

    def test_icc_matches_a_published_example(self) -> None:
        # Shrout & Fleiss (1979) data, judges 1 and 2: ICC(2,1) computed by hand from their ANOVA
        j1 = np.array([9, 6, 8, 7, 10, 6], float)
        j2 = np.array([2, 1, 4, 1, 5, 2], float)
        n, k = 6, 2
        data = np.stack([j1, j2], 1)
        grand = data.mean()
        msr = k * ((data.mean(1) - grand) ** 2).sum() / (n - 1)
        msc = n * ((data.mean(0) - grand) ** 2).sum() / (k - 1)
        mse = ((data - data.mean(1, keepdims=True) - data.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
        expected = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
        self.assertAlmostEqual(ev.icc_a1(j1, j2), expected, places=10)
        self.assertLess(ev.icc_a1(j1, j2), 0.3)  # large systematic difference between the judges

    def test_bland_altman(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.normal(400, 30, 5000)
        x = y + 5 + rng.normal(0, 10, 5000)
        bias, lo, hi = ev.bland_altman(x, y)
        self.assertAlmostEqual(bias, 5, delta=0.5)
        self.assertAlmostEqual(hi - lo, 2 * 1.96 * 10, delta=1.5)

    def test_agreement_drops_missing_pairs(self) -> None:
        x = np.r_[np.arange(30.0), np.nan]
        y = np.r_[np.arange(30.0) + 1, 5.0]
        a = ev.agreement(x, y, np.random.default_rng(0))
        self.assertEqual(a["n"], 30)
        self.assertAlmostEqual(a["bias"], -1.0)


if __name__ == "__main__":
    unittest.main()
