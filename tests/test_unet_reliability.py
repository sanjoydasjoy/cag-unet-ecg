"""U-Net with reliability heads: denoising path unchanged, heads supervised and shared, checkpoint round trip."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sota_baselines.unet12.model import UNet12, UNet12Reliability  # noqa: E402
from thesis_pipeline.evaluation.denoisers import BASELINE_TRAINABLE, build_baseline_module, load_denoiser  # noqa: E402


class UNetReliabilityTest(unittest.TestCase):
    def test_plain_unet_state_dict_and_output_unchanged_by_refactor(self) -> None:
        plain, rel = UNet12(), UNet12Reliability()
        self.assertEqual(sum(p.numel() for p in plain.parameters()), 517_292)  # measured before the refactor
        extra = set(rel.state_dict()) - set(plain.state_dict())
        self.assertTrue(all(k.startswith("rel_") for k in extra), extra)
        self.assertEqual(set(plain.state_dict()) - set(rel.state_dict()), set())
        for p in plain.parameters():
            torch.nn.init.normal_(p, 0.0, 0.05)
        rel.load_state_dict(plain.state_dict(), strict=False)
        plain.eval(), rel.eval()
        x = torch.randn(2, 1003, 12)  # not a multiple of 2**levels: exercises the internal padding
        self.assertTrue(torch.equal(plain(x), rel(x)))
        recon, lead, electrode = rel.forward_with_reliability(x)
        self.assertTrue(torch.equal(recon, plain(x)))
        self.assertEqual(tuple(lead.shape), (2, 1003, 12))
        self.assertEqual(tuple(electrode.shape), (2, 1003, 10))

    def test_reliability_loss_trains_heads_and_shared_encoder(self) -> None:
        torch.manual_seed(0)
        model = UNet12Reliability()
        x = torch.randn(2, 256, 12)
        target_lead = torch.rand(2, 256, 12)
        _recon, lead, _el = model.forward_with_reliability(x)
        F.binary_cross_entropy_with_logits(lead, target_lead).backward()
        self.assertGreater(float(model.rel_lead.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.rel_trunk[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.enc[0][0].weight.grad.abs().sum()), 0.0)  # multi-task: reaches the shared encoder

    def test_head_learns_a_known_severity(self) -> None:
        torch.manual_seed(1)
        model = UNet12Reliability()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        x = torch.randn(4, 128, 12)
        target = (x.abs() > 1.0).float()  # severity equals "this sample is large": learnable from the input
        first = last = 0.0
        for step in range(60):
            opt.zero_grad()
            _r, lead, _e = model.forward_with_reliability(x)
            loss = F.binary_cross_entropy_with_logits(lead, target)
            loss.backward()
            opt.step()
            first = float(loss) if step == 0 else first
            last = float(loss)
        self.assertLess(last, 0.6 * first)

    def test_checkpoint_round_trip_through_the_shared_loader(self) -> None:
        self.assertIn("unet12_rel", BASELINE_TRAINABLE)
        module, meta = build_baseline_module("unet12_rel")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "unet12_rel_electrode_conv_s0"
            run.mkdir()
            torch.save({"arch": meta["arch"], "model_type": "unet12_rel", **meta, "mode": "electrode",
                        "model_state": module.state_dict()}, run / "best_model.pt")
            loaded = load_denoiser(run / "best_model.pt", noise_pools_dir=Path(tmp), device=torch.device("cpu"))
        self.assertEqual((loaded.label, loaded.kind, loaded.train_arm, loaded.has_reliability),
                         ("unet12_rel", "baseline", "electrode", True))
        x = torch.randn(2, 300, 12)
        recon, rel = loaded.run(x, None)
        self.assertEqual(tuple(recon.shape), (2, 300, 12))
        self.assertEqual(tuple(rel.shape), (2, 300, 12))
        self.assertTrue(bool(((rel >= 0) & (rel <= 1)).all()))


if __name__ == "__main__":
    unittest.main()
