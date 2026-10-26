"""The cross-arm analysis recovers a known effect and reports a null effect as not significant."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "experiments" / "analyze_cross_arm.py"


def _fake_rows(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for tarm in ("baseline", "dipole", "electrode"):
        for ck, scale in (("m0_%s_v1_w128_s0" % tarm, 1.0), ("m2_rel_%s_v1_w128_s0" % tarm, 0.8 if tarm == "dipole" else 1.0)):
            for earm in ("baseline", "dipole", "electrode"):
                base = np.random.default_rng({'baseline': 1, 'dipole': 2, 'electrode': 3}[earm]).gamma(4.0, 0.01, n)  # same records/noise for every model
                noise = rng.normal(0, 0.0005, n)
                for i in range(n):
                    rows.append(dict(checkpoint=ck, train_arm=tarm, eval_arm=earm, split="val", ecg_id=i,
                                     out_rmse_mv=abs(base[i] * (scale if (tarm == "dipole" and earm == "dipole") else 1.0) + noise[i]),
                                     in_rmse_mv=base[i] * 2, sev_mean=base[i], sev_max_lead=base[i]))
    return pd.DataFrame(rows)


class CrossArmAnalysisTest(unittest.TestCase):
    def test_known_effect_and_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "pr.csv"
            _fake_rows().to_csv(csv, index=False)
            proc = subprocess.run([sys.executable, str(_SCRIPT), str(csv), "--out", str(Path(tmp) / "rep")], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
            res = json.loads((Path(tmp) / "rep.json").read_text())
            comp = {(c["train_arm"], c["model"], c["eval_arm"]): c for c in res["paired_vs_r0"]}
            eff = comp[("dipole", "m2_rel", "dipole")]
            self.assertLess(eff["hi"], 1.0)                      # true 20 % reduction is detected
            self.assertAlmostEqual(eff["ratio"], 0.8, delta=0.03)
            null = comp[("baseline", "m2_rel", "baseline")]
            self.assertTrue(null["lo"] <= 1.0 <= null["hi"])
            self.assertIn("no denoising", (Path(tmp) / "rep.md").read_text())


if __name__ == "__main__":
    unittest.main()
