from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.uncertainty.estimator import CorruptionUncertaintyEstimator


class TestFiLMAutograd(unittest.TestCase):
    def test_stage4_to_stage5_autograd_flow(self) -> None:
        torch.manual_seed(0)
        b, t, c = 2, 256, 12
        stage2 = torch.randn(b, t, c, dtype=torch.float32)
        stage3 = torch.randn(b, t, c, dtype=torch.float32, requires_grad=True)

        estimator = CorruptionUncertaintyEstimator()
        stage4 = estimator.estimate(stage2, stage3)
        stage5_in = Stage5Inputs(ecg_tensor=stage3, uncertainty_outputs=stage4)
        encoder = FailureAwareEncoderTorch(n_leads=c, d_model=32, nhead=4, num_layers=1)
        _, latent = encoder.encode(stage5_in)

        loss = latent.square().mean()
        loss.backward()
        self.assertIsNotNone(stage3.grad)
        self.assertTrue(torch.isfinite(stage3.grad).all().item())


if __name__ == "__main__":
    unittest.main()
