"""Architecture tests for the model variants and backbones (small tensors, CPU, bounded RAM)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from models.stage4_uncertainty import Stage4MCUncertaintyEstimator, receptive_field
from thesis_pipeline.config import load_config
from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.pipeline.runtime_graph import (
    ArtifactAwareReconstructionHead,
    FailureAwarePhysioPipelineTorch,
    build_reconstruction_head,
)
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer

_CFG, _PATHS = load_config()
_HAS_NOISE = (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()
SMALL = 32  # encoder width for fast tests (multiple of 8)


def _stage4_outputs(b: int, t: int, rel: bool) -> Stage4Outputs:
    torch.manual_seed(0)
    return Stage4Outputs(
        uncertainty_maps=torch.rand(b, t, 12),
        corruption_probs=torch.ones(b, 12) / 12,
        epistemic_scores=torch.ones(b, 12),
        aleatoric_scores=torch.ones(b, 12),
        film_gamma=torch.ones(b, 12),
        film_beta=torch.zeros(b, 12),
        reliability_lead=torch.rand(b, t, 12) if rel else None,
        reliability_electrode=torch.rand(b, t, 10) if rel else None,
    )


def _encoder(variant: str, backbone: str, rel: bool = False) -> FailureAwareEncoderTorch:
    torch.manual_seed(0)
    return FailureAwareEncoderTorch(
        d_model=SMALL, nhead=8, num_layers=1, model_variant=variant, reliability_conditioning=rel, backbone=backbone
    )


class TestEncoder(unittest.TestCase):
    def test_every_parameter_is_used(self) -> None:
        for backbone in ("v1", "v2", "u1"):
            for rel in (False, True):
                for variant in ("m0", "m1", "m2"):
                    enc = _encoder(variant, backbone, rel)
                    s4 = _stage4_outputs(2, 200, rel)
                    x = torch.randn(2, 200, 12)
                    _, z = enc.encode(Stage5Inputs(ecg_tensor=x, uncertainty_outputs=s4))
                    # Perturb the zero-initialised FiLM output layer so its gradient path is exercised too.
                    if variant == "m2":
                        with torch.no_grad():
                            enc.m2_film.net[2].weight.normal_(0, 0.01)
                        _, z = enc.encode(Stage5Inputs(ecg_tensor=x, uncertainty_outputs=s4))
                    z.square().mean().backward()
                    dead = [n for n, p in enc.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
                    self.assertEqual(dead, [], f"{backbone}/{variant}/rel={rel}: unused parameters {dead}")

    def test_m0_and_m1_build_no_m2_modules(self) -> None:
        for variant in ("m0", "m1"):
            names = [n for n, _ in _encoder(variant, "v1").named_parameters()]
            self.assertFalse(any(n.startswith("m2_") for n in names), variant)

    def test_film_is_identity_at_initialisation(self) -> None:
        for backbone in ("v1", "v2", "u1"):
            enc = _encoder("m2", backbone).eval()
            s5 = Stage5Inputs(ecg_tensor=torch.randn(2, 160, 12), uncertainty_outputs=_stage4_outputs(2, 160, False))
            with torch.no_grad():
                _, with_film = enc.encode(s5)
                enc.film_enabled = False
                _, without_film = enc.encode(s5)
            self.assertTrue(torch.allclose(with_film, without_film, atol=1e-6), backbone)

    def test_film_off_ablation_changes_a_trained_film(self) -> None:
        enc = _encoder("m2", "v1").eval()
        with torch.no_grad():
            enc.m2_film.net[2].weight.normal_(0, 0.5)
        s5 = Stage5Inputs(ecg_tensor=torch.randn(1, 160, 12), uncertainty_outputs=_stage4_outputs(1, 160, False))
        with torch.no_grad():
            _, a = enc.encode(s5)
            enc.film_enabled = False
            _, b = enc.encode(s5)
        self.assertFalse(torch.allclose(a, b))

    def test_v2_shapes_for_any_length_and_unbatched(self) -> None:
        enc = _encoder("m2", "v2", rel=True).eval()
        for t in (203, 400, 1001):
            s5 = Stage5Inputs(ecg_tensor=torch.randn(2, t, 12), uncertainty_outputs=_stage4_outputs(2, t, True))
            with torch.no_grad():
                _, z = enc.encode(s5)
            self.assertEqual(tuple(z.shape), (2, t, SMALL))
            self.assertTrue(bool(torch.isfinite(z).all()))
        s4 = _stage4_outputs(1, 300, True)
        s5 = Stage5Inputs(
            ecg_tensor=torch.randn(300, 12),
            uncertainty_outputs=Stage4Outputs(
                uncertainty_maps=s4.uncertainty_maps[0], corruption_probs=s4.corruption_probs[0],
                epistemic_scores=s4.epistemic_scores[0], aleatoric_scores=s4.aleatoric_scores[0],
                film_gamma=s4.film_gamma[0], film_beta=s4.film_beta[0],
                reliability_lead=s4.reliability_lead[0], reliability_electrode=s4.reliability_electrode[0],
            ),
        )
        with torch.no_grad():
            _, z = enc.encode(s5)
        self.assertEqual(tuple(z.shape), (300, SMALL))

    def test_u1_shapes_for_any_length(self) -> None:
        for variant, rel in (("m0", False), ("m1", True), ("m2", True)):
            enc = _encoder(variant, "u1", rel=rel).eval()
            self.assertFalse(hasattr(enc, "transformer"))
            for t in (203, 400, 1001):
                s5 = Stage5Inputs(ecg_tensor=torch.randn(2, t, 12), uncertainty_outputs=_stage4_outputs(2, t, rel))
                with torch.no_grad():
                    _, z = enc.encode(s5)
                self.assertEqual(tuple(z.shape), (2, t, SMALL))
                self.assertTrue(bool(torch.isfinite(z).all()))

    def test_u1_trunk_matches_the_unet_baseline(self) -> None:
        from sota_baselines.unet12.model import UNet12

        enc = FailureAwareEncoderTorch(d_model=128, model_variant="m0", backbone="u1")
        head = ArtifactAwareReconstructionHead(d_model=128)
        trunk = sum(p.numel() for n, p in enc.named_parameters() if n.startswith(("u_enc", "u_down", "u_up", "u_dec")))
        plain = UNet12()
        plain_trunk = sum(p.numel() for n, p in plain.named_parameters() if not n.startswith("out."))
        self.assertEqual(trunk, plain_trunk)  # identical U-Net trunk; only the Stage 6 head and projection differ
        total = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in head.parameters())
        self.assertLess(abs(total - 517_292) / 517_292, 0.05)

    def test_v2_uses_positional_information(self) -> None:
        enc = _encoder("m0", "v2").eval()
        x = torch.zeros(1, 400, 12)  # constant input: only positions can make outputs differ over time
        s5 = Stage5Inputs(ecg_tensor=x, uncertainty_outputs=_stage4_outputs(1, 400, False))
        with torch.no_grad():
            _, z = enc.encode(s5)
        self.assertGreater(float(z[0, 100:300].std(dim=0).mean()), 1e-3)

    def test_invalid_configuration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FailureAwareEncoderTorch(d_model=30, nhead=8)
        with self.assertRaises(ValueError):
            FailureAwareEncoderTorch(backbone="v3")  # type: ignore[arg-type]

    def test_m1_input_channels(self) -> None:
        self.assertEqual(_encoder("m1", "v1").encoder_input_channels, 24)
        self.assertEqual(_encoder("m1", "v2", rel=True).encoder_input_channels, 36)
        self.assertEqual(_encoder("m2", "v2", rel=True).encoder_input_channels, 12)


class TestStage4ReceptiveField(unittest.TestCase):
    def _support(self, dilations: tuple[int, int, int]) -> int:
        torch.manual_seed(0)
        m = Stage4MCUncertaintyEstimator(n_leads=12, dilations=dilations).eval()
        x = torch.zeros(1, 12, 2001, requires_grad=True)
        out = m.backbone(x)
        out[0, :, 1000].sum().backward()
        nz = torch.nonzero(x.grad[0].abs().sum(dim=0) > 0).flatten()
        return int(nz.max() - nz.min() + 1)

    def test_default_receptive_field_is_1_3_seconds(self) -> None:
        self.assertEqual(receptive_field(9, (1, 16, 64)), 649)
        self.assertEqual(self._support((1, 16, 64)), 649)

    def test_thesis_receptive_field_was_50_ms(self) -> None:
        self.assertEqual(self._support((1, 1, 1)), 25)


class TestStage6Head(unittest.TestCase):
    def test_starts_as_residual_corrector(self) -> None:
        head = ArtifactAwareReconstructionHead(d_model=SMALL)
        out = head(torch.randn(2, 50, 12), torch.randn(2, 50, SMALL), _stage4_outputs(2, 50, False))
        self.assertAlmostEqual(float(out["completion_weight"].mean()), float(torch.sigmoid(torch.tensor(-3.0))), places=5)
        self.assertEqual(set(out), {"reconstructed_tensor", "corrected_tensor", "completed_tensor", "completion_weight"})

    def test_reliability_prior_moves_weight_towards_completion(self) -> None:
        head = ArtifactAwareReconstructionHead(d_model=SMALL, reliability_prior=True)
        s4 = _stage4_outputs(1, 40, True)
        low = dataclasses.replace(s4, reliability_lead=torch.full((1, 40, 12), 0.05))
        high = dataclasses.replace(s4, reliability_lead=torch.full((1, 40, 12), 0.95))
        z, x = torch.randn(1, 40, SMALL), torch.randn(1, 40, 12)
        w_low = float(head(x, z, low)["completion_weight"].mean())
        w_high = float(head(x, z, high)["completion_weight"].mean())
        # At init: logit = -3 + logit(R) -> R=0.05 gives w~0.003, R=0.95 gives w~0.49
        self.assertLess(w_low, 0.01)
        self.assertGreater(w_high, 0.4)

    def test_prior_requires_reliability(self) -> None:
        head = ArtifactAwareReconstructionHead(d_model=SMALL, reliability_prior=True)
        with self.assertRaises(ValueError):
            head(torch.randn(1, 10, 12), torch.randn(1, 10, SMALL), _stage4_outputs(1, 10, False))

    def test_builder_rules(self) -> None:
        rel = dataclasses.replace(RuntimeSettings(), reliability_head=True, d_model=192)
        self.assertFalse(build_reconstruction_head(rel, "m0").reliability_prior)  # ablation rung R1
        self.assertTrue(build_reconstruction_head(rel, "m1").reliability_prior)
        self.assertTrue(build_reconstruction_head(rel, "m2").reliability_prior)
        self.assertFalse(build_reconstruction_head(RuntimeSettings(), "m2").reliability_prior)
        self.assertEqual(build_reconstruction_head(rel, "m2").d_model, 192)

    def test_unbatched_output(self) -> None:
        head = ArtifactAwareReconstructionHead(d_model=SMALL)
        out = head(torch.randn(30, 12), torch.randn(30, SMALL), _stage4_outputs(1, 30, False))
        self.assertEqual(tuple(out["reconstructed_tensor"].shape), (30, 12))


class TestSettingsAndTrainer(unittest.TestCase):
    def test_config_equals_defaults_and_roundtrip(self) -> None:
        s = RuntimeSettings.from_config(_CFG)
        self.assertEqual(s, RuntimeSettings())
        v2 = dataclasses.replace(s, backbone="v2", d_model=256, reliability_head=True)
        self.assertEqual(RuntimeSettings.from_dict(v2.to_dict()), v2)

    def test_invalid_settings_rejected(self) -> None:
        for bad in ({"backbone": "v3"}, {"d_model": 100}, {"stage4_dilations": (1, 2)}, {"stage4_dilations": (0, 1, 1)}):
            with self.assertRaises(ValueError, msg=str(bad)):
                dataclasses.replace(RuntimeSettings(), **bad)

    @unittest.skipUnless(_HAS_NOISE, "noise pools not available")
    def test_trainer_rejects_head_width_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            Stage2ToStage7Trainer.build(
                model=ArtifactAwareReconstructionHead(d_model=192), optimizer=None, scheduler=None, fs_hz=500.0,
                noise_pools_dir=_PATHS.noise_pools_dir, device="cpu", settings=RuntimeSettings(),
            )

    @unittest.skipUnless(_HAS_NOISE, "noise pools not available")
    def test_full_runtime_trains_one_step(self) -> None:
        for backbone in ("v2", "u1"):
            settings = dataclasses.replace(RuntimeSettings(), backbone=backbone, d_model=SMALL, reliability_head=True)
            graph = FailureAwarePhysioPipelineTorch(
                fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir, device=torch.device("cpu"), model_variant="m2", settings=settings
            )
            head = build_reconstruction_head(settings, "m2")
            rng = np.random.default_rng(0)
            x = torch.as_tensor(rng.normal(0, 0.3, (1, 1000, 12)), dtype=torch.float32)
            state = graph.run_with_model(x, head, mode="electrode", seed=[3], stage2_config=_CFG["corruption"]["electrode"], noise_split="train")
            loss = state.stage7_loss_system["loss_total"]
            loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)), backbone)
            self.assertNotIn("loss_task_consistency", state.stage7_loss_system)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestCudaDeterminism(unittest.TestCase):
    def test_v2_backward_is_deterministic_on_gpu(self) -> None:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        try:
            grads = []
            for _ in range(2):
                torch.manual_seed(0)
                enc = _encoder("m2", "v2", rel=True).cuda()
                s4 = _stage4_outputs(1, 400, True)
                s4 = Stage4Outputs(**{k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in s4.__dict__.items()})
                x = torch.randn(1, 400, 12, generator=torch.Generator().manual_seed(1)).cuda()
                _, z = enc.encode(Stage5Inputs(ecg_tensor=x, uncertainty_outputs=s4))
                z.square().mean().backward()
                grads.append(torch.cat([p.grad.flatten() for p in enc.parameters()]).cpu())
            self.assertTrue(torch.equal(grads[0], grads[1]))
        finally:
            torch.use_deterministic_algorithms(False)


class TestImportOrder(unittest.TestCase):
    """Each package must import cleanly on its own (catches import cycles hidden by test ordering)."""

    def test_each_package_imports_first(self) -> None:
        modules = [
            "thesis_pipeline.encoder", "thesis_pipeline.pipeline", "thesis_pipeline.training.trainer",
            "thesis_pipeline.data", "thesis_pipeline.corruption", "thesis_pipeline.corruption_electrode",
            "thesis_pipeline.evaluation.realism", "thesis_pipeline.preprocess", "thesis_pipeline.uncertainty",
            "models.stage4_uncertainty", "thesis_pipeline.experiment.baff_batching", "sota_baselines.factory",
        ]
        for mod in modules:
            r = subprocess.run(
                [sys.executable, "-c", f"import {mod}"], cwd=str(_ROOT), env={**__import__("os").environ, "PYTHONPATH": str(_SRC)},
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"import {mod} failed:\n{r.stderr[-800:]}")


if __name__ == "__main__":
    unittest.main()
