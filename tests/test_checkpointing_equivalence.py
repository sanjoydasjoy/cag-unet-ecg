from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.pipeline.runtime_graph import ArtifactAwareReconstructionHead
from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.training.checkpointing import load_checkpoint, save_checkpoint
from models.stage4_uncertainty import Stage4MCUncertaintyEstimator


class TestCheckpointingEquivalence(unittest.TestCase):
    def test_save_load_roundtrip(self) -> None:
        model = ArtifactAwareReconstructionHead(d_model=16, n_leads=12)
        encoder = FailureAwareEncoderTorch(n_leads=12, d_model=16, nhead=4, num_layers=1)
        stage4 = Stage4MCUncertaintyEstimator(n_leads=12)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.99)
        seed_manifest = {"base_seed": 7}
        config_snapshot = {"mode": "baseline", "fs": 500}

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "ckpt.pt"
            save_checkpoint(
                path=ckpt_path,
                model=model,
                encoder=encoder,
                stage4_model=stage4,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=2,
                seed_manifest=seed_manifest,
                config_snapshot=config_snapshot,
            )
            model2 = ArtifactAwareReconstructionHead(d_model=16, n_leads=12)
            encoder2 = FailureAwareEncoderTorch(n_leads=12, d_model=16, nhead=4, num_layers=1)
            stage42 = Stage4MCUncertaintyEstimator(n_leads=12)
            optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=1, gamma=0.99)
            payload = load_checkpoint(
                path=ckpt_path,
                model=model2,
                encoder=encoder2,
                stage4_model=stage42,
                optimizer=optimizer2,
                scheduler=scheduler2,
                map_location="cpu",
            )

            for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
                self.assertTrue(torch.allclose(p1, p2))
            self.assertEqual(int(payload["epoch"]), 2)
            self.assertEqual(payload["seed_manifest"]["base_seed"], 7)


if __name__ == "__main__":
    unittest.main()
