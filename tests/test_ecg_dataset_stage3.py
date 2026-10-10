from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset, assert_raw_dataset_sample
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch, ArtifactAwareReconstructionHead
from thesis_pipeline.preprocess.robust_normalize import (
    apply_stage3_reference_free,
    invert_robust_normalization,
)
from thesis_pipeline.pipeline.tensor_layout import N_LEADS, N_SAMPLES_500HZ


class TestDatasetRawOnlyContract(unittest.TestCase):
    def test_assert_raw_sample_rejects_stage2_stage3_keys(self) -> None:
        clean = torch.zeros(N_SAMPLES_500HZ, N_LEADS, dtype=torch.float32)
        base = {
            "clean_ecg": clean,
            "label": None,
            "ecg_id": 1,
            "split": "train",
        }
        for forbidden in ("corrupted_ecg", "stage2_corrupted", "norm_median", "stage3"):
            with self.subTest(forbidden=forbidden):
                sample = {**base, forbidden: clean}
                with self.assertRaisesRegex(AssertionError, "Dataset leak detected"):
                    assert_raw_dataset_sample(sample)

    @patch("thesis_pipeline.data.ecg_dataset.read_clean_ecg_time_lead")
    def test_dataset_getitem_raw_only(self, mock_read: MagicMock) -> None:
        mock_read.return_value = (
            np.zeros((N_SAMPLES_500HZ, N_LEADS), dtype=np.float32),
            {"fs": 500},
        )
        ds = PTBXLECGDataset.__new__(PTBXLECGDataset)
        ds.fs_hz = 500
        ds.split = "train"
        ds.return_torch = True
        ds._records = [(42, MagicMock())]
        ds.paths = MagicMock()
        ds._record_base_path = lambda _row: Path("dummy")
        ds._extract_label = lambda _row: "label"

        sample = ds.__getitem__(0)
        self.assertEqual(set(sample.keys()), {"clean_ecg", "label", "ecg_id", "split"})
        self.assertEqual(sample["ecg_id"], 42)
        self.assertEqual(sample["split"], "train")
        self.assertEqual(tuple(sample["clean_ecg"].shape), (N_SAMPLES_500HZ, N_LEADS))


class TestReferenceFreeNormalizePreprocess(unittest.TestCase):
    """Stage 3 math lives in preprocess/robust_normalize (runtime path), not dataset."""

    def test_invertibility_time_lead_layout(self) -> None:
        shape = (N_SAMPLES_500HZ, N_LEADS)
        clean = np.random.default_rng(0).normal(0.0, 0.5, size=shape).astype(np.float32)
        corrupted = clean + 0.1
        st3 = apply_stage3_reference_free(corrupted, clean=clean)
        offset, scale = st3["norm_median"], st3["norm_scale"]
        self.assertTrue(np.allclose(clean, invert_robust_normalization(st3["clean_ecg_normalized"], offset, scale), atol=1e-5))
        self.assertTrue(np.allclose(corrupted, invert_robust_normalization(st3["stage3_preprocessed"], offset, scale), atol=1e-5))


class TestRuntimeGraphStage2Stage3Outputs(unittest.TestCase):
    @unittest.skipUnless(
        Path(_PROJECT_ROOT / "configs" / "default.yaml").exists(),
        "config required for noise pool paths",
    )
    def test_runtime_produces_corrupted_and_normalized(self) -> None:
        from thesis_pipeline.config import load_config

        cfg, paths = load_config()
        if not paths.noise_pools_dir.exists():
            self.skipTest("noise_pools_dir not available")

        device = torch.device("cpu")
        runtime = FailureAwarePhysioPipelineTorch(
            fs_hz=500.0,
            noise_pools_dir=paths.noise_pools_dir,
            device=device,
        )
        model = ArtifactAwareReconstructionHead(d_model=128, n_leads=12).to(device)
        clean = torch.randn(1000, N_LEADS, dtype=torch.float32, device=device)  # 2 s keeps CPU attention small

        state = runtime.run_with_model(
            clean_ecg=clean,
            stage6_model=model,
            mode="baseline",
            seed=0,
            stage2_config=cfg.get("corruption", {}).get("baseline"),
            enforce_contracts=False,
            noise_split="train",
        )

        self.assertIsNotNone(state.stage2_corrupted_tensor)
        self.assertIsNotNone(state.stage3_preprocessed_tensor)
        self.assertIsNotNone(state.clean_ecg_normalized)
        self.assertNotEqual(
            float(torch.mean(state.stage2_corrupted_tensor - state.clean_ecg_tensor)),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
