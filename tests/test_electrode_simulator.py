"""Physics and reproducibility tests for the electrode and dipole corruption arms (WORK_PLAN 3.8)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption_electrode import (
    DipoleCorruptionEngine,
    ElectrodeCorruptionEngine,
    electrodes_to_leads,
    leads_to_electrodes,
)
from thesis_pipeline.corruption_electrode.artifacts import (
    common_mode_powerline,
    powerline_component,
    sample_lead_off,
    sample_reversal,
)
from thesis_pipeline.corruption_electrode.contact_state import ContactState, markov_envelope, sample_contact_state
from thesis_pipeline.corruption_electrode.lead_matrix import (
    DIPOLE_TO_LEADS,
    ELECTRODES,
    LEAD_FROM_ELECTRODES,
    LEAD_FROM_ELECTRODES_NO_WCT,
    LEADS_TO_DIPOLE,
    RL_INDEX,
    independent_lead_indices,
    lead_matrix,
)
from thesis_pipeline.corruption_electrode.severity import draw_snr_db, total_snr_db
from thesis_pipeline.evaluation.lead_consistency import lead_consistency_residuals
from thesis_pipeline.pipeline.stage2_ops import STAGE2_MODES, apply_stage2

_CFG, _PATHS = load_config()
_HAS_NOISE = (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()
_HAS_CALIB = (_PATHS.project_root / "data" / "calibration" / "severity_additive_train.json").exists()
_HAS_PTBXL = _PATHS.ptbxl_database_csv.exists() and (_PATHS.splits_dir / "MANIFEST_INFO.json").exists()
FS = 500.0
N = 5000


def _synthetic_ecg(seed: int = 0) -> np.ndarray:
    """Physically consistent 12-lead ECG-like signal (periodic beats), limb relations exact."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    beat = np.zeros(N)
    for k in range(int(10 * 1.2)):
        beat += np.exp(-0.5 * ((t - 0.4 - 0.85 * k) / 0.012) ** 2)
    leads8 = np.stack([beat * rng.uniform(0.4, 1.2) for _ in range(8)], axis=1) + 0.01 * rng.normal(size=(N, 8))
    x = np.zeros((N, 12))
    x[:, [0, 1, 6, 7, 8, 9, 10, 11]] = leads8
    x[:, 2] = x[:, 1] - x[:, 0]
    x[:, 3] = -(x[:, 0] + x[:, 1]) / 2
    x[:, 4] = x[:, 0] - x[:, 1] / 2
    x[:, 5] = x[:, 1] - x[:, 0] / 2
    return x.astype(np.float32)


def _electrode_engine(seed: int, split: str = "train") -> ElectrodeCorruptionEngine:
    return ElectrodeCorruptionEngine(FS, _PATHS.noise_pools_dir, np.random.default_rng(seed), split)


class TestLeadMatrix(unittest.TestCase):
    def test_rank_and_gauge(self) -> None:
        self.assertEqual(np.linalg.matrix_rank(LEAD_FROM_ELECTRODES), 8)
        self.assertLess(np.abs(LEAD_FROM_ELECTRODES @ np.ones(9)).max(), 1e-12)
        self.assertLess(np.abs(LEAD_FROM_ELECTRODES_NO_WCT[:6] - LEAD_FROM_ELECTRODES[:6]).max(), 1e-12)

    def test_projection_satisfies_limb_relations(self) -> None:
        e = np.random.default_rng(0).normal(size=(2000, 9))
        for wct in (True, False):
            leads = electrodes_to_leads(e, wct_propagation=wct)
            self.assertLess(lead_consistency_residuals(leads)["mean_rms"], 1e-12)

    def test_roundtrip_on_synthetic(self) -> None:
        x = _synthetic_ecg()
        y = electrodes_to_leads(leads_to_electrodes(x))
        self.assertLess(np.abs(y - x).max(), 1e-6)

    @unittest.skipUnless(_HAS_PTBXL, "PTB-XL / manifests not available")
    def test_roundtrip_on_real_ptbxl_within_quantization(self) -> None:
        import pandas as pd

        from thesis_pipeline.data.ptbxl import read_clean_ecg_time_lead

        frame = pd.read_csv(_PATHS.splits_dir / "clean_val.csv")
        for rel in frame["filename_hr"].iloc[:8]:
            x, _ = read_clean_ecg_time_lead(_PATHS.ptbxl_root / rel, expected_fs=500)
            self.assertLess(np.abs(electrodes_to_leads(leads_to_electrodes(x)) - x).max(), 0.002)

    def test_wct_propagation_of_a_limb_artifact(self) -> None:
        n = np.zeros((10, 9))
        n[:, 0] = 1.0  # artifact on RA only
        with_wct = n @ lead_matrix(True).T
        without = n @ lead_matrix(False).T
        self.assertTrue(np.allclose(with_wct[:, 6:], -1.0 / 3.0))
        self.assertTrue(np.allclose(without[:, 6:], 0.0))
        self.assertTrue(np.allclose(with_wct[:, :6], without[:, :6]))

    def test_precordial_artifact_stays_local(self) -> None:
        n = np.zeros((10, 9))
        n[:, 5] = 1.0  # V3
        out = n @ lead_matrix(True).T
        self.assertTrue(np.allclose(out[:, 8], 1.0))
        self.assertTrue(np.allclose(np.delete(out, 8, axis=1), 0.0))

    def test_dipole_projection(self) -> None:
        self.assertEqual(DIPOLE_TO_LEADS.shape, (12, 3))
        noise = np.random.default_rng(1).normal(size=(500, 3)) @ DIPOLE_TO_LEADS.T
        self.assertLess(lead_consistency_residuals(noise)["mean_rms"], 1e-12)
        # Dower: lead I = 0.632 X - 0.235 Y + 0.059 Z
        self.assertTrue(np.allclose(DIPOLE_TO_LEADS[0], [0.632, -0.235, 0.059], atol=2e-3))
        # inverse Dower composed with the forward projection is the identity on the dipole
        forward = DIPOLE_TO_LEADS[list(independent_lead_indices())]
        self.assertTrue(np.allclose(LEADS_TO_DIPOLE @ forward, np.eye(3), atol=1e-9))

    def test_electrode_order(self) -> None:
        self.assertEqual(len(ELECTRODES), 10)
        self.assertEqual(ELECTRODES[RL_INDEX], "RL")


class TestContactState(unittest.TestCase):
    def test_envelope_bounds_and_duty_cycle(self) -> None:
        env = markov_envelope(np.random.default_rng(0), 500 * 3000, 500.0, 1.0, 3.0, 0.2)
        self.assertGreaterEqual(float(env.min()), 0.0)
        self.assertLessEqual(float(env.max()), 1.0)
        self.assertAlmostEqual(float(env.mean()), 0.25, delta=0.05)

    def test_invalid_durations_rejected(self) -> None:
        with self.assertRaises(ValueError):
            markov_envelope(np.random.default_rng(0), 100, 500.0, 0.0, 1.0, 0.1)

    def test_state_shapes_and_impedance(self) -> None:
        cs = sample_contact_state(np.random.default_rng(1), N, FS, {})
        self.assertEqual(cs.motion_env.shape, (N, 9))
        self.assertEqual(cs.muscle_env.shape, (N, 9))
        self.assertAlmostEqual(float(cs.impedance.mean()), 1.0, places=9)
        self.assertGreaterEqual(cs.rl_extra, 0.0)

    def test_decoupling_lowers_envelope_correlation(self) -> None:
        def mean_offdiag_corr(shared: bool) -> float:
            vals = []
            for s in range(12):
                cs = sample_contact_state(np.random.default_rng(s), 500 * 120, FS, {"inter_electrode_coupling": shared})
                c = np.corrcoef(cs.motion_env.T)
                vals.append(c[np.triu_indices(9, 1)].mean())
            return float(np.mean(vals))

        self.assertGreater(mean_offdiag_corr(True), mean_offdiag_corr(False) + 0.05)


class TestArtifacts(unittest.TestCase):
    def test_equal_powerline_coupling_cancels_in_every_lead(self) -> None:
        rng = np.random.default_rng(0)
        contact = ContactState(
            motion_env=np.ones((N, 9)), muscle_env=np.ones((N, 9)), impedance=np.ones(9), rl_extra=0.0
        )
        pl = powerline_component(rng, contact, N, FS, {})
        self.assertGreater(float(np.abs(pl).max()), 0.5)
        self.assertLess(np.abs(pl @ LEAD_FROM_ELECTRODES.T).max(), 1e-12)

    def test_impedance_imbalance_survives_projection(self) -> None:
        rng = np.random.default_rng(0)
        z = np.ones(9)
        z[1] = 3.0
        contact = ContactState(np.ones((N, 9)), np.ones((N, 9)), z / z.mean(), 0.0)
        leads = powerline_component(rng, contact, N, FS, {}) @ LEAD_FROM_ELECTRODES.T
        self.assertGreater(float(np.abs(leads[:, 0]).max()), 0.1)  # LA is in lead I

    def test_common_mode_is_near_mains(self) -> None:
        cm = common_mode_powerline(np.random.default_rng(0), N, FS, {"mains_hz": 50.0, "mains_jitter_hz": 0.15})
        spec = np.abs(np.fft.rfft(cm * np.hanning(N)))
        freqs = np.fft.rfftfreq(N, 1 / FS)
        self.assertAlmostEqual(float(freqs[int(np.argmax(spec))]), 50.0, delta=0.5)

    def test_reversal_default_off_and_forced_kinds(self) -> None:
        perm, kind = sample_reversal(np.random.default_rng(0), {"enabled": False})
        self.assertTrue(np.array_equal(perm, np.arange(9)) and kind is None)
        for name, pair in (("LA-RA", (1, 0)), ("LA-LL", (1, 2)), ("RA-LL", (0, 2))):
            perm, kind = sample_reversal(np.random.default_rng(0), {"enabled": True, "prob": 1.0, "kind": name})
            self.assertEqual(kind, name)
            self.assertEqual((perm[pair[0]], perm[pair[1]]), (pair[1], pair[0]))
        with self.assertRaises(ValueError):
            sample_reversal(np.random.default_rng(0), {"enabled": True, "prob": 1.0, "kind": "bogus"})

    def test_lead_off_clipped_and_off_by_default_when_disabled(self) -> None:
        s, f, el = sample_lead_off(np.random.default_rng(0), N, FS, {"enabled": False})
        self.assertEqual((float(s.max()), len(el)), (0.0, 0))
        s, f, el = sample_lead_off(np.random.default_rng(1), N, FS, {"enabled": True, "prob": 1.0, "rail_mv": 5.0})
        self.assertGreaterEqual(len(el), 1)
        self.assertLessEqual(float(np.abs(f).max()), 5.0)
        self.assertTrue(0.0 <= float(s.min()) and float(s.max()) <= 1.0 + 1e-9)


@unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
class TestElectrodeEngine(unittest.TestCase):
    base = {"snr_db_range": [3.0, 3.0], "snr_calibration": None}

    def test_no_corruption_returns_clean(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "components": {"motion": False, "emg": False, "baseline": False, "powerline": False},
               "lead_off": {"enabled": False}, "reversal": {"enabled": False}}
        out, info = _electrode_engine(0).apply(x, cfg)
        self.assertTrue(np.array_equal(out, x))
        self.assertEqual(float(info["lead_severity"].max()), 0.0)

    def test_deterministic_and_seed_sensitive(self) -> None:
        x = _synthetic_ecg()
        a, ia = _electrode_engine(7).apply(x, self.base)
        b, ib = _electrode_engine(7).apply(x, self.base)
        c, _ = _electrode_engine(8).apply(x, self.base)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(ia["electrode_severity"], ib["electrode_severity"]))
        self.assertFalse(np.array_equal(a, c))

    def test_artifact_obeys_limb_relations_even_with_failures(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "lead_off": {"enabled": True, "prob": 1.0}, "reversal": {"enabled": True, "prob": 1.0}}
        for seed in range(6):
            out, info = _electrode_engine(seed).apply(x, cfg)
            self.assertLess(lead_consistency_residuals(out.astype(np.float64) - x)["mean_rms"], 2e-6)
            self.assertTrue(info["lead_off_electrodes"])
            self.assertIsNotNone(info["reversal"])

    def test_additive_targets_snr(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "lead_off": {"enabled": False}, "reversal": {"enabled": False}}
        for seed in range(5):
            out, info = _electrode_engine(seed).apply(x, cfg)
            self.assertAlmostEqual(total_snr_db(x, out), 3.0, delta=0.02)
            self.assertAlmostEqual(info["snr_target_db"], 3.0, places=9)

    def test_la_ra_reversal_swaps_leads(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "components": {"motion": False, "emg": False, "baseline": False, "powerline": False},
               "lead_off": {"enabled": False}, "reversal": {"enabled": True, "prob": 1.0, "kind": "LA-RA"}}
        out, info = _electrode_engine(0).apply(x, cfg)
        self.assertEqual(info["reversal"], "LA-RA")
        self.assertLess(np.abs(out[:, 0] + x[:, 0]).max(), 2e-3)  # I -> -I
        self.assertLess(np.abs(out[:, 1] - x[:, 2]).max(), 2e-3)  # II -> III
        self.assertLess(np.abs(out[:, 6:] - x[:, 6:]).max(), 2e-3 + float(np.abs(x[:, :3]).max()))
        self.assertGreater(float(info["electrode_severity"][:, [0, 1]].mean()), 0.3)  # RA, LA flagged
        self.assertLess(float(info["electrode_severity"][:, [4, 5, 6, 7, 8, 9]].mean()), 0.3)

    def test_lead_off_is_flagged_and_localised(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "components": {"motion": False, "emg": False, "baseline": False, "powerline": False},
               "lead_off": {"enabled": True, "prob": 1.0}, "reversal": {"enabled": False}}
        for seed in range(8):
            out, info = _electrode_engine(seed).apply(x, cfg)
            sev = info["electrode_severity"]
            for name in info["lead_off_electrodes"]:
                col = ELECTRODES.index(name)
                self.assertGreater(float(sev[:, col].max()), 0.8, f"{name} lead-off not flagged (seed {seed})")
            self.assertEqual(sev.shape, (N, 10))
            self.assertEqual(info["lead_severity"].shape, (N, 12))
            self.assertTrue(0.0 <= float(sev.min()) and float(sev.max()) < 1.0 + 1e-6)

    def test_precordial_lead_off_does_not_touch_other_precordials(self) -> None:
        x = _synthetic_ecg()
        cfg = {**self.base, "components": {"motion": False, "emg": False, "baseline": False, "powerline": False},
               "lead_off": {"enabled": True, "prob": 1.0}, "reversal": {"enabled": False}}
        checked = 0
        for seed in range(40):
            out, info = _electrode_engine(seed).apply(x, cfg)
            names = info["lead_off_electrodes"]
            if len(names) == 1 and names[0].startswith("V"):
                v = 6 + int(names[0][1]) - 1
                other = [i for i in range(6, 12) if i != v]
                self.assertLess(np.abs(out[:, other] - x[:, other]).max(), 1e-5)
                self.assertLess(np.abs(out[:, :6] - x[:, :6]).max(), 1e-5)
                checked += 1
        self.assertGreater(checked, 0)

    def test_limb_lead_off_reaches_precordial_leads_via_wct(self) -> None:
        x = _synthetic_ecg()
        base = {**self.base, "components": {"motion": False, "emg": False, "baseline": False, "powerline": False},
                "lead_off": {"enabled": True, "prob": 1.0}, "reversal": {"enabled": False}}
        seen = {True: [], False: []}
        for wct in (True, False):
            for seed in range(40):
                out, info = _electrode_engine(seed).apply(x, {**base, "wct_propagation": wct})
                names = info["lead_off_electrodes"]
                if len(names) == 1 and names[0] in ("RA", "LA", "LL"):
                    seen[wct].append(float(np.abs(out[:, 6:] - x[:, 6:]).max()))
        self.assertTrue(seen[True] and seen[False])
        self.assertGreater(min(seen[True]), 0.1)
        self.assertLess(max(seen[False]), 1e-5)

    def test_ablation_flags_change_output_and_run(self) -> None:
        x = _synthetic_ecg()
        ref, _ = _electrode_engine(3).apply(x, self.base)
        for flag in ({"inter_electrode_coupling": False}, {"wct_propagation": False}, {"components": {"powerline": False}}):
            out, _ = _electrode_engine(3).apply(x, {**self.base, **flag})
            self.assertFalse(np.array_equal(out, ref), flag)

    def test_split_isolation_changes_noise(self) -> None:
        x = _synthetic_ecg()
        a, _ = _electrode_engine(5, "train").apply(x, self.base)
        b, _ = _electrode_engine(5, "test").apply(x, self.base)
        self.assertFalse(np.array_equal(a, b))

    def test_requires_exactly_one_severity_source(self) -> None:
        with self.assertRaises(ValueError):
            _electrode_engine(0).apply(_synthetic_ecg(), {"snr_calibration": None, "snr_db_range": None})
        with self.assertRaises(ValueError):
            _electrode_engine(0).apply(_synthetic_ecg(), {"snr_calibration": "x.json", "snr_db_range": [0, 1]})

    def test_bad_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _electrode_engine(0).apply(np.zeros((N, 8), dtype=np.float32), self.base)


@unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
class TestDipoleEngine(unittest.TestCase):
    base = {"snr_db_range": [0.0, 0.0], "snr_calibration": None}

    def _engine(self, seed: int) -> DipoleCorruptionEngine:
        return DipoleCorruptionEngine(FS, _PATHS.noise_pools_dir, np.random.default_rng(seed), "train")

    def test_noise_has_rank_three_and_obeys_limb_relations(self) -> None:
        x = _synthetic_ecg()
        out, info = self._engine(0).apply(x, self.base)
        artifact = out.astype(np.float64) - x
        s = np.linalg.svd(artifact[:, list(independent_lead_indices())], compute_uv=False)
        self.assertGreater(s[2] / s[0], 1e-3)
        self.assertLess(s[3] / s[0], 1e-5)
        self.assertLess(lead_consistency_residuals(artifact)["mean_rms"], 2e-6)
        self.assertIsNone(info["electrode_severity"])
        self.assertEqual(info["lead_severity"].shape, (N, 12))

    def test_hits_target_snr_and_is_deterministic(self) -> None:
        x = _synthetic_ecg()
        a, _ = self._engine(2).apply(x, self.base)
        b, _ = self._engine(2).apply(x, self.base)
        self.assertTrue(np.array_equal(a, b))
        self.assertAlmostEqual(total_snr_db(x, a), 0.0, delta=0.02)


@unittest.skipUnless(_HAS_NOISE and _HAS_CALIB, "noise pools / severity calibration not available")
class TestSeverityCalibration(unittest.TestCase):
    def test_draws_stay_inside_calibrated_range(self) -> None:
        import json

        calib = json.loads((_PATHS.project_root / "data" / "calibration" / "severity_additive_train.json").read_text())
        q = calib["snr_db_quantiles"]
        draws = [draw_snr_db(np.random.default_rng(i), {"snr_calibration": "data/calibration/severity_additive_train.json"}) for i in range(200)]
        self.assertGreaterEqual(min(draws), q[0] - 1e-9)
        self.assertLessEqual(max(draws), q[-1] + 1e-9)
        self.assertAlmostEqual(float(np.median(draws)), q[50], delta=1.0)

    def test_arms_are_severity_matched(self) -> None:
        x = _synthetic_ecg()
        cfg = {"snr_calibration": "data/calibration/severity_additive_train.json"}
        snr = {"dipole": [], "electrode": []}
        for seed in range(60):
            d, _ = DipoleCorruptionEngine(FS, _PATHS.noise_pools_dir, np.random.default_rng(seed), "train").apply(x, cfg)
            e, _ = _electrode_engine(seed).apply(
                x, {**cfg, "lead_off": {"enabled": False}, "reversal": {"enabled": False}}
            )
            snr["dipole"].append(total_snr_db(x, d))
            snr["electrode"].append(total_snr_db(x, e))
        self.assertAlmostEqual(float(np.mean(snr["dipole"])), float(np.mean(snr["electrode"])), delta=0.7)


@unittest.skipUnless(_HAS_NOISE and _HAS_CALIB, "noise pools / severity calibration not available")
class TestStage2Integration(unittest.TestCase):
    def test_all_modes_run_and_additive_violates_limb_relations(self) -> None:
        x = _synthetic_ecg()
        residual = {}
        for mode in STAGE2_MODES:
            cfg = _CFG["corruption"].get(mode)
            out, state = apply_stage2(
                x, fs_hz=FS, noise_pools_dir=_PATHS.noise_pools_dir, mode=mode, seed=11, noise_split="val", stage2_config=cfg
            )
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(np.isfinite(out).all())
            residual[mode] = lead_consistency_residuals(out.astype(np.float64) - x)["mean_rms"]
        self.assertGreater(residual["baseline"], 1e-3)
        self.assertLess(residual["dipole"], 2e-6)
        self.assertLess(residual["electrode"], 2e-6)

    def test_state_carries_ground_truth_for_electrode_arm(self) -> None:
        _, state = apply_stage2(
            _synthetic_ecg(), fs_hz=FS, noise_pools_dir=_PATHS.noise_pools_dir, mode="electrode", seed=3,
            noise_split="test", stage2_config=_CFG["corruption"]["electrode"],
        )
        self.assertEqual(state["electrode_severity"].shape, (N, 10))
        self.assertEqual(state["lead_severity"].shape, (N, 12))
        self.assertEqual(state["arm"], "electrode")


_WIDE = "data/calibration/severity_wide_train.json"
_HAS_WIDE = (_PATHS.project_root / _WIDE).exists()


@unittest.skipUnless(_HAS_NOISE and _HAS_WIDE, "noise pools / wide severity table not available")
class TestWideSeverityAndMix(unittest.TestCase):
    def test_wide_table_shape_and_range(self) -> None:
        import json

        q = json.loads((_PATHS.project_root / _WIDE).read_text())["snr_db_quantiles"]
        self.assertEqual(len(q), 101)
        self.assertAlmostEqual(q[0], -5.0, delta=0.05)
        self.assertAlmostEqual(q[-1], 30.0, delta=0.05)
        self.assertTrue(all(b >= a for a, b in zip(q, q[1:])))
        self.assertTrue(10.0 < q[50] < 14.0)  # median of the 70/30 real-like + stress mixture

    def test_additive_arm_can_hit_a_total_snr_target(self) -> None:
        from thesis_pipeline.corruption.engine import CorruptionEngine, default_config

        x = _synthetic_ecg()
        cfg = default_config()
        cfg["structural"] = {"enabled": False}
        cfg["total_snr_db_range"] = [10.0, 10.0]
        for seed in range(4):
            out = CorruptionEngine(FS, _PATHS.noise_pools_dir, np.random.default_rng(seed), "train").apply(x, cfg)
            self.assertAlmostEqual(total_snr_db(x, out), 10.0, delta=0.02)

    def test_all_arms_share_one_severity_distribution(self) -> None:
        from thesis_pipeline.corruption.engine import CorruptionEngine

        x = _synthetic_ecg()
        base = dict(_CFG["corruption"]["baseline"])
        base["structural"] = {"enabled": False}
        snr = {"additive": [], "dipole": [], "electrode": []}
        for seed in range(80):
            rng = lambda: np.random.default_rng(seed)  # noqa: E731
            snr["additive"].append(total_snr_db(x, CorruptionEngine(FS, _PATHS.noise_pools_dir, rng(), "val").apply(x, base)))
            d, _ = DipoleCorruptionEngine(FS, _PATHS.noise_pools_dir, rng(), "val").apply(x, _CFG["corruption"]["dipole"])
            snr["dipole"].append(total_snr_db(x, d))
            e_cfg = {**_CFG["corruption"]["electrode"], "lead_off": {"enabled": False}, "reversal": {"enabled": False}}
            e, _ = ElectrodeCorruptionEngine(FS, _PATHS.noise_pools_dir, rng(), "val").apply(x, e_cfg)
            snr["electrode"].append(total_snr_db(x, e))
        means = {k: float(np.mean(v)) for k, v in snr.items()}
        self.assertLess(max(means.values()) - min(means.values()), 3.0, means)
        for k, v in snr.items():
            self.assertGreater(float(np.percentile(v, 95)), 22.0, k)  # real-like mild noise is represented
            self.assertLess(float(np.percentile(v, 5)), 3.0, k)  # stress regime is represented

    def test_component_alpha_controls_the_mix(self) -> None:
        x = _synthetic_ecg()
        cfg = {"snr_db_range": [10.0, 10.0], "snr_calibration": None, "lead_off": {"enabled": False},
               "reversal": {"enabled": False}, "component_alpha": {"baseline": 400.0, "motion": 1.0, "emg": 1.0, "powerline": 1.0}}
        shares = [_electrode_engine(s).apply(x, cfg)[1]["component_shares"]["baseline"] for s in range(6)]
        self.assertGreater(float(np.mean(shares)), 0.9)

    def test_yaml_arms_use_the_wide_table_and_tuned_mix(self) -> None:
        for arm in ("baseline", "dipole", "electrode"):
            c = _CFG["corruption"][arm]
            key = "total_snr_calibration" if arm == "baseline" else "snr_calibration"
            self.assertEqual(c[key], _WIDE)
        self.assertGreater(_CFG["corruption"]["electrode"]["component_alpha"]["baseline"],
                           _CFG["corruption"]["electrode"]["component_alpha"]["powerline"])


if __name__ == "__main__":
    unittest.main()
