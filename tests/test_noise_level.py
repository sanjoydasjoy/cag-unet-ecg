"""Noise-level estimator unit tests (light: no model forward, short records)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_electrode_simulator import _synthetic_ecg
from thesis_pipeline.evaluation.noise_level import N_FEATURES, SNR_CLIP_DB, NoiseLevelModel, noise_features


class TestNoiseLevel(unittest.TestCase):
    def test_features_finite_and_noise_sensitive(self) -> None:
        x = _synthetic_ecg(0).astype(np.float64)
        rng = np.random.default_rng(0)
        clean = noise_features(x + 0.002 * rng.normal(size=x.shape), 500.0)
        noisy = noise_features(x + 0.08 * rng.normal(size=x.shape), 500.0)
        self.assertEqual(clean.shape, (N_FEATURES,))
        self.assertTrue(np.all(np.isfinite(clean)) and np.all(np.isfinite(noisy)))
        # more white noise => more high-frequency power fraction (feature index 7: 40-60 Hz band)
        self.assertGreater(noisy[7], clean[7])

    def test_too_few_beats_returns_none(self) -> None:
        self.assertIsNone(noise_features(np.zeros((5000, 12)), 500.0))

    def test_fit_recovers_a_linear_relation_and_clips(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(400, N_FEATURES))
        y = 12.0 + 3.0 * x[:, 0] - 2.0 * x[:, 3]
        m = NoiseLevelModel.fit(x, y, l2=1e-6)
        self.assertLess(float(np.abs(m.predict(x) - np.clip(y, *SNR_CLIP_DB)).max()), 0.05)
        self.assertEqual(float(m.predict(np.full((1, N_FEATURES), 1e3)).max()), SNR_CLIP_DB[1])

    def test_dict_roundtrip(self) -> None:
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(50, N_FEATURES)), rng.normal(size=50)
        m = NoiseLevelModel.fit(x, y)
        m2 = NoiseLevelModel.from_dict(m.to_dict())
        self.assertTrue(np.array_equal(m.predict(x), m2.predict(x)))


if __name__ == "__main__":
    unittest.main()
