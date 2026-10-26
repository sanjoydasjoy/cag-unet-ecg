"""Real-noise metrics, real-noise analysis, mixed training arm, and the fair baseline modules."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sota_baselines.cbam_dae.model import CbamDaeFullRecord  # noqa: E402
from test_electrode_simulator import FS, _synthetic_ecg  # noqa: E402
from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.evaluation.denoisers import build_baseline_module  # noqa: E402
from thesis_pipeline.evaluation.real_noise_metrics import record_metrics  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import MIXED_ARMS, apply_stage2, mixed_arm_for_seed, stage2_config_for  # noqa: E402

_CFG, _PATHS = load_config()
_HAS_NOISE = (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


class RealNoiseMetricsTest(unittest.TestCase):
    def test_identity_and_flattening(self) -> None:
        x = _synthetic_ecg(0)
        same = record_metrics(x, x, FS, with_intervals=False)
        self.assertAlmostEqual(same["qrs_amp_ratio"], 1.0, places=6)
        self.assertLess(same["lead_consistency_mv"], 1e-6)  # synthetic leads satisfy the relations (float rounding only)
        half = record_metrics(0.5 * x, x, FS, with_intervals=False)
        self.assertAlmostEqual(half["qrs_amp_ratio"], 0.5, places=6)
        broken = x.copy()
        broken[:, 2] += 0.1  # lead III no longer equals II - I
        self.assertGreater(record_metrics(broken, x, FS, with_intervals=False)["lead_consistency_mv"], 0.01)


def _fake_real_csv(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    qt_dev = rng.normal(400, 30, n)
    noisy = rng.random((n, 12)) < 0.2
    rows = []
    for ecg_id in range(n):
        base = dict(split="realnoise_dev", ecg_id=ecg_id, lead_consistency_mv=0.0003, beat_residual_mv=0.04,
                    qrs_amp_ratio=1.0, qrs_ms=90.0, pr_ms=150.0, labels_resolved=1,
                    **{f"noisy_{l}": int(noisy[ecg_id, i]) for i, l in enumerate(LEADS)})
        rows.append({**base, "checkpoint": "input", "label": "input", "kind": "input", "train_arm": "-",
                     "qt_ms": qt_dev[ecg_id] + rng.normal(0, 20)})
        for arm, err in (("baseline", 20.0), ("electrode", 8.0)):  # electrode-trained: closer to the device QT
            rel = noisy[ecg_id] * 0.6 + rng.random(12) * 0.4  # informative reliability
            rows.append({**base, "checkpoint": f"m2_rel_{arm}_v1_w128_s0", "label": "m2_rel", "kind": "proposed",
                         "train_arm": arm, "beat_residual_mv": 0.03, "qt_ms": qt_dev[ecg_id] + rng.normal(0, err),
                         **{f"rel_{l}": rel[i] for i, l in enumerate(LEADS)}})
    return pd.DataFrame(rows), qt_dev


class RealNoiseAnalysisTest(unittest.TestCase):
    def _run(self, n_dev_rows: int) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            df, qt_dev = _fake_real_csv()
            df.to_csv(Path(tmp) / "r.csv", index=False)
            feat = Path(tmp) / "plus" / "features"
            feat.mkdir(parents=True)
            ids = np.arange(n_dev_rows)
            qt = np.full(n_dev_rows, 400.0)
            qt[: len(qt_dev)] = qt_dev
            dev = pd.DataFrame({"ecg_id": ids, "QRS_Dur_Global": 90.0, "QT_Int_Global": qt, "PR_Int_Global": 150.0})
            dev.to_csv(feat / "12sl_features.csv", index=False)
            proc = subprocess.run([sys.executable, str(_ROOT / "scripts" / "experiments" / "analyze_real_noise.py"),
                                   str(Path(tmp) / "r.csv"), "--ptbxl-plus-dir", str(Path(tmp) / "plus"),
                                   "--out", str(Path(tmp) / "rep")], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
            return json.loads((Path(tmp) / "rep.json").read_text())

    def test_tier3_and_reliability(self) -> None:
        res = self._run(20001)
        t3 = [r for r in res["tier3_vs_additive"] if r["train_arm"] == "electrode"][0]
        self.assertLess(t3["qt_err_diff"][2], 0.0)  # electrode-trained QT error lower, CI below 0
        self.assertGreater(min(r["auroc"] for r in res["reliability_auroc"]), 0.8)

    def test_truncated_ptbxl_plus_is_refused(self) -> None:
        res = self._run(500)
        self.assertIn("truncated", res["device_intervals"])
        self.assertNotIn("interval_vs_input", res)


class MixedArmTest(unittest.TestCase):
    def test_arm_choice_is_seeded_and_uses_all_arms(self) -> None:
        arms = [mixed_arm_for_seed(s) for s in range(300)]
        self.assertEqual(arms, [mixed_arm_for_seed(s) for s in range(300)])
        counts = {a: arms.count(a) for a in MIXED_ARMS}
        self.assertTrue(all(70 < c < 130 for c in counts.values()), counts)
        bundle = stage2_config_for(_CFG, "mixed")
        self.assertEqual(sorted(bundle["configs"]), sorted(MIXED_ARMS))

    @unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
    def test_mixed_record_equals_its_pure_arm(self) -> None:
        clean = _synthetic_ecg(3)[:1000]
        bundle = stage2_config_for(_CFG, "mixed")
        for seed in (11, 12, 13):
            arm = mixed_arm_for_seed(seed)
            mixed, state = apply_stage2(clean, fs_hz=FS, noise_pools_dir=_PATHS.noise_pools_dir, mode="mixed",
                                        seed=seed, noise_split="val", stage2_config=bundle)
            pure, _ = apply_stage2(clean, fs_hz=FS, noise_pools_dir=_PATHS.noise_pools_dir, mode=arm, seed=seed,
                                   noise_split="val", stage2_config=_CFG["corruption"][arm])
            self.assertEqual(state["mixed_arm"], arm)
            np.testing.assert_array_equal(mixed, pure)


class BaselineModuleTest(unittest.TestCase):
    def test_full_record_shapes_and_window_equivalence(self) -> None:
        for name in ("unet12", "cbam_dae"):
            m, meta = build_baseline_module(name)
            m.eval()
            x = torch.randn(2, 1000, 12)
            with torch.no_grad():
                self.assertEqual(tuple(m(x).shape), (2, 1000, 12), name)
            self.assertIn("arch", meta)
        cb = CbamDaeFullRecord().eval()
        x = torch.randn(1, 1024, 12)
        with torch.no_grad():
            full = cb(x)
            alone = cb.net(x[:, 512:1024, 5].reshape(1, 1, 512)).reshape(-1)
        torch.testing.assert_close(full[0, 512:1024, 5], alone, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
