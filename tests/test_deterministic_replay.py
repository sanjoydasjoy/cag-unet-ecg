from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.pipeline.runtime_graph import ArtifactAwareReconstructionHead
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs
from thesis_pipeline.training.device import apply_determinism


class TestDeterministicReplay(unittest.TestCase):
    def test_forward_deterministic_same_seed(self) -> None:
        apply_determinism(seed=42, deterministic_algorithms=True)
        b, t, c, d = 1, 128, 12, 16
        model = ArtifactAwareReconstructionHead(d_model=d, n_leads=c).eval()
        stage3 = torch.randn(b, t, c)
        latent = torch.randn(b, t, d)
        stage4 = Stage4Outputs(
            uncertainty_maps=torch.abs(torch.randn(b, t, c)),
            corruption_probs=torch.ones(b, c) / float(c),
            epistemic_scores=torch.ones(b, c) * 0.1,
            aleatoric_scores=torch.ones(b, c) * 0.1,
            film_gamma=torch.ones(b, c),
            film_beta=torch.zeros(b, c),
        )

        out1 = model(stage3, latent, stage4)["reconstructed_tensor"]
        apply_determinism(seed=42, deterministic_algorithms=True)
        model2 = ArtifactAwareReconstructionHead(d_model=d, n_leads=c).eval()
        model2.load_state_dict(model.state_dict())
        out2 = model2(stage3, latent, stage4)["reconstructed_tensor"]
        self.assertTrue(torch.allclose(out1, out2, atol=1e-7, rtol=1e-7))


if __name__ == "__main__":
    unittest.main()
