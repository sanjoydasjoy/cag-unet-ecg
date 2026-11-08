"""Train-to-convergence rules: warm-up, LR halving on plateau, early stopping, time budget, resume state."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.training.convergence import EarlyStopper, WarmupThenPlateau, out_of_time  # noqa: E402


def _opt(lr: float = 1e-3) -> torch.optim.Optimizer:
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


class WarmupThenPlateauTest(unittest.TestCase):
    def test_warmup_reaches_base_lr(self) -> None:
        opt = _opt()
        sch = WarmupThenPlateau(opt, warmup_steps=10)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-4)
        for _ in range(20):
            sch.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3)

    def test_halves_after_patience_and_respects_floor(self) -> None:
        opt = _opt()
        sch = WarmupThenPlateau(opt, warmup_steps=0, patience=2, min_lr_ratio=0.25)
        sch.epoch_end(1.0)  # improvement
        for _ in range(3):  # 3 epochs without improvement > patience 2 -> halve
            sch.epoch_end(1.0)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-4)
        for _ in range(12):
            sch.epoch_end(1.0)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 2.5e-4)  # floor 0.25 x base

    def test_state_round_trip(self) -> None:
        opt = _opt()
        sch = WarmupThenPlateau(opt, warmup_steps=5, patience=1)
        for _ in range(7):
            sch.step()
        sch.epoch_end(1.0)
        sch.epoch_end(1.0)
        sch.epoch_end(1.0)
        opt2 = _opt()
        sch2 = WarmupThenPlateau(opt2, warmup_steps=5, patience=1)
        sch2.load_state_dict(sch.state_dict())
        self.assertAlmostEqual(opt2.param_groups[0]["lr"], opt.param_groups[0]["lr"])
        self.assertEqual(sch2.bad_epochs, sch.bad_epochs)


class AnnealTailTest(unittest.TestCase):
    def test_cosine_tail_from_current_lr_to_one_percent_and_state_roundtrip(self) -> None:
        opt = _opt()
        sch = WarmupThenPlateau(opt, warmup_steps=0)
        sch.epoch_end(1.0)
        for _ in range(3):  # plateau: one halving
            sch.epoch_end(1.0)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-4)
        sch.begin_anneal(4)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-4)  # first tail epoch starts at the current LR
        lrs = []
        for _ in range(4):
            sch.epoch_end(0.5)  # metric must not matter in the tail
            lrs.append(opt.param_groups[0]["lr"])
        self.assertTrue(all(a > b for a, b in zip(lrs, lrs[1:])))
        self.assertAlmostEqual(lrs[-1], 5e-4 * 0.01, places=9)
        other = WarmupThenPlateau(_opt(), warmup_steps=0)
        other.load_state_dict(sch.state_dict())
        self.assertEqual((other.anneal_total, other.anneal_done), (4, 4))

    def test_old_checkpoint_state_without_anneal_keys_still_loads(self) -> None:
        sch = WarmupThenPlateau(_opt(), warmup_steps=0)
        state = {k: v for k, v in sch.state_dict().items() if not k.startswith("anneal")}
        WarmupThenPlateau(_opt(), warmup_steps=0).load_state_dict(state)


class EarlyStopperTest(unittest.TestCase):
    def test_stops_after_patience_and_ignores_tiny_gains(self) -> None:
        s = EarlyStopper(patience=3, min_rel_improvement=0.01)
        self.assertFalse(s.update(1.0))
        self.assertFalse(s.update(0.999))  # < 1 % gain: not an improvement
        self.assertFalse(s.update(0.998))
        self.assertTrue(s.update(0.997))
        s2 = EarlyStopper.from_state(s.state_dict(), patience=3)
        self.assertEqual(s2.epochs_since_best, 3)

    def test_real_improvement_resets(self) -> None:
        s = EarlyStopper(patience=2)
        s.update(1.0)
        s.update(1.0)
        self.assertFalse(s.update(0.9))
        self.assertEqual(s.epochs_since_best, 0)


class TimeBudgetTest(unittest.TestCase):
    def test_out_of_time(self) -> None:
        self.assertFalse(out_of_time(3600, 600, 0))
        self.assertFalse(out_of_time(3600, 600, 2.0))
        self.assertTrue(out_of_time(6600, 600, 2.0))


if __name__ == "__main__":
    unittest.main()
