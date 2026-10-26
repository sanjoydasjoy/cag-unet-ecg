"""Stage 2/3 prepared in DataLoader workers must be bit-identical to the in-process path (only speed may change)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import Subset

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, PreparedTrainDataset, make_train_loader, train_batches  # noqa: E402

_CFG, _PATHS = load_config()
_READY = _PATHS.ptbxl_database_csv.exists() and (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()


@unittest.skipUnless(_READY, "PTB-XL or NSTDB noise pools not available")
class ParallelStage2Test(unittest.TestCase):
    def _check(self, mode: str, num_workers: int, epoch: int) -> None:
        settings = RuntimeSettings.from_config(_CFG)
        config = stage2_config_for(_CFG, mode)
        base = PTBXLECGDataset(split=TRAIN_SPLIT, paths=_PATHS, cfg=_CFG, fs_hz=500, return_torch=True)
        ds = PreparedTrainDataset(Subset(base, range(6)), fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir,
                                  settings=settings, mode=mode, stage2_config=config, base_seed=3)
        graph = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir,
                                                device=torch.device("cpu"), model_variant="m0", settings=settings)
        loader = make_train_loader(ds, batch_size=3, num_workers=num_workers, base_seed=3, epoch=epoch, pin_memory=False)
        n = 0
        for batch in train_batches(loader, base_seed=3, epoch=epoch, mode=mode, stage2_config=config):
            got = graph.prepared_to_device(batch["prepared"])
            ref = graph._stage2_stage3(batch["clean_ecg"], mode, batch["sample_seeds"], config,
                                       noise_split=batch["noise_split"], return_gt=True)
            for k in range(6):
                self.assertTrue(torch.equal(got[k], ref[k]), f"{mode} workers={num_workers} tensor {k} differs")
            for key in ("lead", "electrode", "electrode_mask"):
                self.assertTrue(torch.equal(got[6][key], ref[6][key]), f"{mode} gt {key} differs")
            n += 1
        self.assertEqual(n, 2)

    def test_electrode_in_process_loader(self) -> None:
        self._check("electrode", 0, epoch=1)

    def test_electrode_two_workers(self) -> None:
        self._check("electrode", 2, epoch=2)

    def test_mixed_two_workers(self) -> None:
        self._check("mixed", 2, epoch=0)

    def test_epoch_changes_the_noise(self) -> None:
        settings = RuntimeSettings.from_config(_CFG)
        base = PTBXLECGDataset(split=TRAIN_SPLIT, paths=_PATHS, cfg=_CFG, fs_hz=500, return_torch=True)
        ds = PreparedTrainDataset(Subset(base, range(1)), fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir,
                                  settings=settings, mode="electrode", stage2_config=_CFG["corruption"]["electrode"], base_seed=0)
        ds.set_epoch(0)
        a = ds[0]["prepared"][1]
        ds.set_epoch(1)
        b = ds[0]["prepared"][1]
        self.assertFalse((a == b).all(), "fresh noise each epoch expected")


if __name__ == "__main__":
    unittest.main()
