"""Multi-lead U-Net control baseline, baseline factory, shared training batches and the model-selection rule."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sota_baselines._vendor_adapter import BaselineNotConfiguredError
from sota_baselines.factory import BASELINE_MODEL_TYPES, build_baseline
from sota_baselines.unet12.model import DEFAULT_WIDTHS, UNet12
from thesis_pipeline.experiment.baff_batching import record_seed
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, collate_raw, make_train_loader, train_batches


def _load_selection_module():
    path = _ROOT / "scripts" / "experiments" / "run_model_selection.py"
    spec = importlib.util.spec_from_file_location("run_model_selection", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestUNet12(unittest.TestCase):
    def test_identity_at_init_and_any_length(self) -> None:
        torch.manual_seed(0)
        m = UNet12()
        for t in (999, 1000, 1003):
            x = torch.randn(2, t, 12)
            self.assertTrue(torch.equal(m(x), x))

    def test_size_matches_documented_value(self) -> None:
        n = sum(p.numel() for p in UNet12().parameters())
        self.assertEqual(DEFAULT_WIDTHS, (16, 32, 64, 128))
        self.assertAlmostEqual(n / 1e3, 517.3, delta=0.1)

    def test_learns_and_all_parameters_get_gradient(self) -> None:
        torch.manual_seed(0)
        m = UNet12()
        x, y = torch.randn(2, 256, 12), torch.randn(2, 256, 12)
        torch.nn.functional.mse_loss(m(x), y).backward()
        # The zero-initialised output layer gets gradient first; everything else after one step.
        self.assertGreater(float(m.out.weight.grad.abs().sum()), 0.0)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        opt.step()
        opt.zero_grad()
        torch.nn.functional.mse_loss(m(x), y).backward()
        dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
        self.assertEqual(dead, [])

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            UNet12(widths=(16,))
        with self.assertRaises(ValueError):
            UNet12()(torch.randn(2, 100, 8))

    def test_odd_widths_build(self) -> None:
        UNet12(widths=(18, 36, 72, 144))


class TestFactory(unittest.TestCase):
    def test_unet12_registered_and_requires_weights(self) -> None:
        self.assertIn("unet12", BASELINE_MODEL_TYPES)
        with self.assertRaises(BaselineNotConfiguredError):
            build_baseline("unet12", weights_path=None)

    def test_unet12_loads_trained_payload(self) -> None:
        torch.manual_seed(0)
        m = UNet12()
        with torch.no_grad():
            m.out.weight.normal_(0, 0.01)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "best_model.pt"
            torch.save({"arch": "UNet12", "widths": list(DEFAULT_WIDTHS), "model_state": m.state_dict()}, path)
            den = build_baseline("unet12", weights_path=str(path))
            x = torch.randn(1, 500, 12)
            self.assertTrue(torch.allclose(den(x), m.eval()(x), atol=1e-6))
            self.assertEqual(den.provenance.name, "unet12")


class _FakeDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 10

    def __getitem__(self, i: int) -> dict:
        return {"clean_ecg": torch.full((50, 12), float(i)), "ecg_id": 100 + i, "label": None, "split": TRAIN_SPLIT}


class TestSharedTrainingBatches(unittest.TestCase):
    def test_seeds_split_and_cap(self) -> None:
        loader = make_train_loader(_FakeDataset(), batch_size=3, num_workers=0, base_seed=7, epoch=2, pin_memory=False)
        batches = list(train_batches(loader, base_seed=7, epoch=2, mode="electrode", stage2_config={}, max_steps=2))
        self.assertEqual(len(batches), 2)
        for b in batches:
            self.assertEqual(b["noise_split"], "train")
            self.assertEqual(b["sample_seeds"], [record_seed(TRAIN_SPLIT, i, 7, 2) for i in b["ecg_ids"]])

    def test_order_is_reproducible_per_epoch(self) -> None:
        def ids(epoch: int) -> list[int]:
            loader = make_train_loader(_FakeDataset(), batch_size=10, num_workers=0, base_seed=1, epoch=epoch, pin_memory=False)
            return next(iter(loader))["ecg_ids"]

        self.assertEqual(ids(0), ids(0))
        self.assertNotEqual(ids(0), ids(1))

    def test_collate_raw(self) -> None:
        out = collate_raw([_FakeDataset()[0], _FakeDataset()[1]])
        self.assertEqual(tuple(out["clean_ecg"].shape), (2, 50, 12))
        self.assertEqual(out["ecg_ids"], [100, 101])


class TestSelectionRule(unittest.TestCase):
    def setUp(self) -> None:
        self.sel = _load_selection_module()

    def _row(self, cand: str, rmse: float, params: int, finite: bool = True) -> dict:
        return {"candidate": cand, "primary_val_rmse_mv": rmse, "n_parameters": params, "real_input_finite": finite}

    def test_lowest_rmse_wins(self) -> None:
        d = self.sel.select([self._row("a", 0.10, 1_000), self._row("b", 0.08, 2_000)])
        self.assertEqual(d["chosen"], "b")

    def test_smaller_model_within_two_percent_preferred(self) -> None:
        d = self.sel.select([self._row("big", 0.0800, 2_000_000), self._row("small", 0.0815, 600_000)])
        self.assertEqual(d["best_by_rmse"], "big")
        self.assertEqual(d["chosen"], "small")

    def test_smaller_model_outside_tolerance_not_preferred(self) -> None:
        d = self.sel.select([self._row("big", 0.0800, 2_000_000), self._row("small", 0.0830, 600_000)])
        self.assertEqual(d["chosen"], "big")

    def test_failed_or_non_finite_candidates_excluded(self) -> None:
        rows = [self._row("bad", 0.01, 10, finite=False), {"candidate": "err", "n_parameters": 5, "error": "x"},
                self._row("ok", 0.09, 100)]
        self.assertEqual(self.sel.select(rows)["chosen"], "ok")
        with self.assertRaises(RuntimeError):
            self.sel.select([self._row("bad", 0.01, 10, finite=False)])


if __name__ == "__main__":
    unittest.main()
