from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs


class TestContractFailFast(unittest.TestCase):
    def test_invalid_stage4_probability_hard_fails(self) -> None:
        t, c = 128, 12
        u = torch.abs(torch.randn(t, c))
        with self.assertRaises(ValueError):
            Stage4Outputs(
                uncertainty_maps=u,
                corruption_probs=torch.ones(c) * 2.0,
                epistemic_scores=torch.ones(c),
                aleatoric_scores=torch.ones(c),
                film_gamma=torch.ones(c),
                film_beta=torch.zeros(c),
            )

    def test_stage5_shape_mismatch_hard_fails(self) -> None:
        t, c = 128, 12
        s4 = Stage4Outputs(
            uncertainty_maps=torch.abs(torch.randn(t, c)),
            corruption_probs=torch.ones(c) / float(c),
            epistemic_scores=torch.ones(c) * 0.1,
            aleatoric_scores=torch.ones(c) * 0.1,
            film_gamma=torch.ones(c),
            film_beta=torch.zeros(c),
        )
        with self.assertRaises(ValueError):
            Stage5Inputs(ecg_tensor=torch.zeros(t - 1, c), uncertainty_outputs=s4)

    def test_contract_blocks_backward_with_invalid_tensor(self) -> None:
        t, c = 64, 12
        s4 = Stage4Outputs(
            uncertainty_maps=torch.abs(torch.randn(t, c)),
            corruption_probs=torch.ones(c) / float(c),
            epistemic_scores=torch.ones(c) * 0.1,
            aleatoric_scores=torch.ones(c) * 0.1,
            film_gamma=torch.ones(c),
            film_beta=torch.zeros(c),
        )
        bad = torch.zeros(t, c)
        bad[0, 0] = float("nan")
        bad.requires_grad_()
        with self.assertRaises(ValueError):
            _ = Stage5Inputs(ecg_tensor=bad, uncertainty_outputs=s4)


if __name__ == "__main__":
    unittest.main()
