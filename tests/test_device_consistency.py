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


class TestDeviceConsistency(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cpu_cuda_consistency(self) -> None:
        torch.manual_seed(0)
        b, t, c, d = 1, 64, 12, 16
        cpu_model = ArtifactAwareReconstructionHead(d_model=d, n_leads=c).eval()
        cuda_model = ArtifactAwareReconstructionHead(d_model=d, n_leads=c).eval().cuda()
        cuda_model.load_state_dict(cpu_model.state_dict())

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

        cpu_out = cpu_model(stage3, latent, stage4)["reconstructed_tensor"]
        stage4_cuda = Stage4Outputs(
            uncertainty_maps=stage4.uncertainty_maps.cuda(),
            corruption_probs=stage4.corruption_probs.cuda(),
            epistemic_scores=stage4.epistemic_scores.cuda(),
            aleatoric_scores=stage4.aleatoric_scores.cuda(),
            film_gamma=stage4.film_gamma.cuda(),
            film_beta=stage4.film_beta.cuda(),
        )
        cuda_out = cuda_model(stage3.cuda(), latent.cuda(), stage4_cuda)["reconstructed_tensor"].cpu()
        self.assertTrue(torch.allclose(cpu_out, cuda_out, atol=1e-5, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
