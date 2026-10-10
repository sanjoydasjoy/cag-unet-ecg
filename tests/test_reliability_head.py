"""Reliability head, ground-truth plumbing and realism-analysis tests (WORK_PLAN 4.1-4.3, 3.9)."""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
for _p in (str(_SRC_DIR), str(_PROJECT_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.stage4_uncertainty import Stage4MCUncertaintyEstimator
from test_electrode_simulator import _synthetic_ecg
from thesis_pipeline.config import load_config
from thesis_pipeline.corruption_electrode.severity import SEVERITY_REF_FLOOR_MV, reference_amplitude, severity_map
from thesis_pipeline.evaluation.realism import (
    FEATURE_NAMES,
    beat_residual,
    discriminator_auc,
    ks_distance,
    residual_features,
    severity_match,
)
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch, build_reconstruction_head
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs
from thesis_pipeline.training.checkpointing import save_checkpoint
from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer

_CFG, _PATHS = load_config()
_HAS_NOISE = (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()
_HAS_CALIB = (_PATHS.project_root / "data" / "calibration" / "severity_additive_train.json").exists()
_REL = dataclasses.replace(RuntimeSettings(), reliability_head=True)
CROP = 1000  # 2 s crops keep CPU attention/backward cheap (5000 samples needs GBs of RAM); code paths are length-independent


class TestStage4Head(unittest.TestCase):
    def test_disabled_head_adds_no_parameters_or_outputs(self) -> None:
        off = Stage4MCUncertaintyEstimator(n_leads=12)
        on = Stage4MCUncertaintyEstimator(n_leads=12, reliability_head=True)
        self.assertGreater(sum(p.numel() for p in on.parameters()), sum(p.numel() for p in off.parameters()))
        out = off(torch.randn(2, 200, 12), num_passes=3, layout="channels_last")
        self.assertIsNone(out.reliability_lead_logits)

    def test_enabled_head_shapes(self) -> None:
        m = Stage4MCUncertaintyEstimator(n_leads=12, reliability_head=True)
        out = m(torch.randn(2, 200, 12), num_passes=3, layout="channels_last")
        self.assertEqual(tuple(out.reliability_lead_logits.shape), (2, 200, 12))
        self.assertEqual(tuple(out.reliability_electrode_logits.shape), (2, 200, 10))
        out_cf = m(torch.randn(2, 12, 200), num_passes=3, layout="channels_first")
        self.assertEqual(tuple(out_cf.reliability_electrode_logits.shape), (2, 10, 200))

    def test_head_learns_a_severity_target(self) -> None:
        """Bursts of known amplitude in random leads/time spans; target severity is 1 inside a burst."""
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        b, t, c = 4, 400, 12
        x = 0.1 * rng.normal(size=(b, t, c))
        target = np.zeros((b, t, c))
        for i in range(b):
            for lead in rng.choice(c, size=4, replace=False):
                a = int(rng.integers(0, t - 120))
                x[i, a : a + 120, lead] += rng.normal(0.0, 2.0, size=120)
                target[i, a : a + 120, lead] = 1.0
        x_t = torch.as_tensor(x, dtype=torch.float32)
        y_t = torch.as_tensor(target, dtype=torch.float32)
        m = Stage4MCUncertaintyEstimator(n_leads=12, reliability_head=True)
        opt = torch.optim.Adam(m.parameters(), lr=5e-3)
        losses = []
        for _ in range(80):
            opt.zero_grad()
            out = m(x_t, num_passes=2, layout="channels_last")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out.reliability_lead_logits, y_t)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        self.assertLess(losses[-1], 0.75 * losses[0])
        with torch.no_grad():
            prob = torch.sigmoid(m(x_t, num_passes=4, layout="channels_last").reliability_lead_logits)
        burst = prob[y_t == 1.0].mean().item()
        quiet = prob[y_t == 0.0].mean().item()
        self.assertGreater(burst, quiet + 0.15)


class TestContract(unittest.TestCase):
    def _base(self, **kw):
        t, c = 50, 12
        return dict(
            uncertainty_maps=torch.rand(t, c),
            corruption_probs=torch.ones(c) / c,
            epistemic_scores=torch.ones(c),
            aleatoric_scores=torch.ones(c),
            film_gamma=torch.ones(c),
            film_beta=torch.zeros(c),
            **kw,
        )

    def test_valid_and_invalid_reliability(self) -> None:
        Stage4Outputs(**self._base(reliability_lead=torch.rand(50, 12), reliability_electrode=torch.rand(50, 10)))
        with self.assertRaises(ValueError):
            Stage4Outputs(**self._base(reliability_lead=torch.rand(50, 11)))
        with self.assertRaises(ValueError):
            Stage4Outputs(**self._base(reliability_lead=torch.rand(50, 12) + 1.0))
        with self.assertRaises(ValueError):
            Stage4Outputs(**self._base(reliability_electrode=torch.full((50, 10), float("nan"))))


@unittest.skipUnless(_HAS_NOISE and _HAS_CALIB, "noise pools / severity calibration not available")
class TestRuntimeWithReliability(unittest.TestCase):
    def _graph(self, variant: str, settings: RuntimeSettings = _REL, **flags) -> FailureAwarePhysioPipelineTorch:
        return FailureAwarePhysioPipelineTorch(
            fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir, device=torch.device("cpu"),
            model_variant=variant, settings=settings, **flags,
        )

    def _run(self, graph, mode: str, split: str = "train", n: int = 2, **kw):
        x = torch.as_tensor(np.stack([_synthetic_ecg(i)[:CROP] for i in range(n)]), dtype=torch.float32)
        model = build_reconstruction_head(graph.settings, graph.model_variant)
        return graph.run_with_model(
            clean_ecg=x, stage6_model=model, mode=mode, seed=[5 + i for i in range(n)],
            stage2_config=_CFG["corruption"].get(mode), noise_split=split, **kw,
        ), model

    def test_all_variants_run_and_supervise(self) -> None:
        for variant, channels in (("m0", 12), ("m1", 36), ("m2", 12)):
            graph = self._graph(variant)
            self.assertEqual(graph.encoder.encoder_input_channels, channels)
            state, _ = self._run(graph, "electrode")
            losses = state.stage7_loss_system
            for key in ("loss_total", "loss_reliability_lead", "loss_reliability_electrode"):
                self.assertTrue(bool(torch.isfinite(losses[key])), (variant, key))
            self.assertGreater(float(losses["loss_reliability_lead"]), 0.0)
            self.assertGreater(float(losses["loss_reliability_electrode"]), 0.0)
            out = state.stage4_uncertainty_outputs
            self.assertEqual(tuple(out.reliability_lead.shape), (2, CROP, 12))
            self.assertEqual(tuple(out.reliability_electrode.shape), (2, CROP, 10))

    def test_electrode_loss_only_where_arm_provides_ground_truth(self) -> None:
        graph = self._graph("m2")
        state, _ = self._run(graph, "baseline")
        self.assertEqual(float(state.stage7_loss_system["loss_reliability_electrode"]), 0.0)
        self.assertGreater(float(state.stage7_loss_system["loss_reliability_lead"]), 0.0)
        self.assertFalse(bool(state.reliability_gt["electrode_mask"].any()))
        state, _ = self._run(graph, "electrode")
        self.assertTrue(bool(state.reliability_gt["electrode_mask"].all()))

    def test_lead_ground_truth_is_arm_agnostic_and_matches_definition(self) -> None:
        graph = self._graph("m2")
        for mode in ("baseline", "dipole", "electrode"):
            state, _ = self._run(graph, mode, n=1)
            gt = state.reliability_gt["lead"][0].numpy()
            clean = state.clean_ecg_tensor[0].numpy().astype(np.float64)
            corrupted = state.stage2_corrupted_tensor[0].numpy().astype(np.float64)
            expected = severity_map(corrupted - clean, reference_amplitude(clean, SEVERITY_REF_FLOOR_MV), 500)
            self.assertTrue(np.allclose(gt, expected, atol=1e-6), mode)
            self.assertTrue(0.0 <= float(gt.min()) and float(gt.max()) < 1.0)

    def test_head_off_has_no_reliability_terms(self) -> None:
        graph = self._graph("m2", settings=RuntimeSettings())
        state, _ = self._run(graph, "electrode")
        self.assertIsNone(state.stage4_uncertainty_outputs.reliability_lead)
        self.assertEqual(float(state.stage7_loss_system["loss_reliability_lead"]), 0.0)

    def test_gradient_reaches_head_from_reconstruction_in_m2_not_m1(self) -> None:
        weights = dataclasses.replace(RuntimeSettings().loss_weights, reliability_lead=0.0, reliability_electrode=0.0)
        settings = dataclasses.replace(_REL, loss_weights=weights)
        for variant, expect_grad in (("m2", True), ("m1", False)):
            graph = self._graph(variant, settings=settings)
            state, model = self._run(graph, "electrode")
            for p in list(graph.stage4_model.parameters()) + list(graph.encoder.parameters()) + list(model.parameters()):
                p.grad = None
            state.stage7_loss_system["loss_reconstruction"].backward()
            grad = graph.stage4_model.rel_lead.weight.grad
            got = grad is not None and float(grad.abs().sum()) > 0.0
            self.assertEqual(got, expect_grad, variant)

    def test_conditioning_off_ablation_zeroes_what_the_encoder_sees(self) -> None:
        graph = self._graph("m2", ablate_uncertainty_maps_zero=True)
        state, _ = self._run(graph, "electrode", n=1)
        out = state.stage4_uncertainty_outputs
        self.assertEqual(float(out.reliability_lead.abs().max()), 0.0)
        self.assertEqual(float(out.uncertainty_maps.abs().max()), 0.0)

    def test_checkpoint_roundtrip_restores_head(self) -> None:
        trainer = Stage2ToStage7Trainer.build(
            model=build_reconstruction_head(_REL, "m2"), optimizer=None, scheduler=None, fs_hz=500.0,
            noise_pools_dir=_PATHS.noise_pools_dir, device="cpu", model_variant="m2", settings=_REL,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c.pt"
            save_checkpoint(
                path=path, model=trainer.model, encoder=trainer.runtime_graph.encoder,
                stage4_model=trainer.runtime_graph.stage4_model, optimizer=trainer.optimizer,
                scheduler=trainer.scheduler, epoch=0, seed_manifest={},
                config_snapshot={"model_variant": "m2", "encoder_input_channels": 12, "runtime_settings": _REL.to_dict()},
            )
            loaded, _ = build_trainer_from_checkpoint(path, noise_pools_dir=_PATHS.noise_pools_dir, device=torch.device("cpu"))
        self.assertTrue(loaded.runtime_graph.settings.reliability_head)
        self.assertTrue(
            torch.equal(trainer.runtime_graph.stage4_model.rel_lead.weight, loaded.runtime_graph.stage4_model.rel_lead.weight)
        )

    def test_real_input_path_returns_reliability(self) -> None:
        graph = self._graph("m2")
        x = torch.as_tensor(np.stack([_synthetic_ecg(0)[:CROP]]), dtype=torch.float32)
        with torch.no_grad():
            state = graph.run_real_with_model(x, build_reconstruction_head(graph.settings, graph.model_variant))
        self.assertEqual(tuple(state.stage4_uncertainty_outputs.reliability_electrode.shape), (1, CROP, 10))

    def test_encoder_rejects_missing_reliability(self) -> None:
        graph = self._graph("m2", settings=RuntimeSettings())
        graph.encoder.reliability_conditioning = True  # simulate misconfiguration
        with self.assertRaises(ValueError):
            self._run(graph, "baseline", n=1)


class TestRealismModule(unittest.TestCase):
    def _record(self, seed: int, noise: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = _synthetic_ecg(0).astype(np.float64)
        return x + noise * rng.normal(size=x.shape)

    def test_residual_features_are_finite_and_noise_sensitive(self) -> None:
        low = residual_features(beat_residual(self._record(1, 0.01), 500.0), 500.0)
        high = residual_features(beat_residual(self._record(1, 0.05), 500.0), 500.0)
        for name in (*FEATURE_NAMES, "residual_snr_db"):
            self.assertTrue(np.isfinite(low[name]), name)
        self.assertGreater(low["residual_snr_db"], high["residual_snr_db"] + 8.0)
        self.assertGreater(low["bsqi"], 0.0)

    def test_too_few_beats_returns_none(self) -> None:
        self.assertIsNone(beat_residual(np.zeros((5000, 12)), 500.0))

    def test_discriminator_separates_and_does_not_separate(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(size=(200, 6))
        self.assertGreater(discriminator_auc(a, a + 1.5, np.random.default_rng(1)), 0.95)
        self.assertAlmostEqual(discriminator_auc(a, rng.normal(size=(200, 6)), np.random.default_rng(1)), 0.5, delta=0.1)

    def test_ks_and_severity_matching(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        self.assertEqual(ks_distance(x, x), 0.0)
        self.assertGreater(ks_distance(x, x + 3.0), 0.8)  # analytic KS for a 3-sigma shift is 0.866
        real = rng.normal(5, 2, size=300)
        synth = rng.normal(8, 6, size=900)
        r_idx, s_idx = severity_match(real, synth, np.random.default_rng(0))
        self.assertEqual(len(r_idx), len(s_idx))
        self.assertLess(abs(float(real[r_idx].mean()) - float(synth[s_idx].mean())), 1.0)


if __name__ == "__main__":
    unittest.main()
