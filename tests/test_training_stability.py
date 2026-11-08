"""Training-stability tests: fp16-safe reliability prior, warm-up/cosine schedule, divergence guard."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.pipeline.runtime_graph import ArtifactAwareReconstructionHead
from thesis_pipeline.training.loops import LoopConfig, parameters_finite, train_one_epoch
from thesis_pipeline.training.trainer import WarmupCosine


class ReliabilityPriorHalfPrecisionTest(unittest.TestCase):
    def test_saturated_fp16_reliability_gives_finite_output_and_gradients(self) -> None:
        head = ArtifactAwareReconstructionHead(d_model=8, reliability_prior=True)
        x = torch.randn(2, 50, 12)
        z = torch.randn(2, 50, 8, requires_grad=True)
        # fp16 cannot represent 1 - 1e-4: exactly 1.0 and 0.0 are what AMP produces for a saturated sigmoid.
        r = torch.cat([torch.ones(2, 50, 6), torch.zeros(2, 50, 6)], dim=-1).half()
        out = head(x, z, SimpleNamespace(reliability_lead=r))
        self.assertTrue(torch.isfinite(out["reconstructed_tensor"]).all())
        out["reconstructed_tensor"].sum().backward()
        self.assertTrue(torch.isfinite(head.prior_scale.grad).all())
        self.assertTrue(torch.isfinite(z.grad).all())


class WarmupCosineTest(unittest.TestCase):
    def test_shape(self) -> None:
        f = WarmupCosine(total_steps=1000, warmup_steps=100, min_ratio=0.05)
        self.assertAlmostEqual(f(0), 0.01)
        self.assertAlmostEqual(f(99), 1.0)
        self.assertAlmostEqual(f(100), 1.0)
        self.assertAlmostEqual(f(1000), 0.05, places=6)
        values = [f(i) for i in range(100, 1001)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(values, values[1:])))
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in values))

    def test_warmup_longer_than_run_is_clamped(self) -> None:
        f = WarmupCosine(total_steps=10, warmup_steps=500)
        self.assertTrue(all(0 < f(i) <= 1.0 for i in range(11)))


class DivergenceGuardTest(unittest.TestCase):
    def test_consecutive_non_finite_batches_raise_with_diagnostics(self) -> None:
        model = torch.nn.Linear(2, 2)
        encoder = torch.nn.Linear(2, 2)
        stage4 = torch.nn.Linear(2, 2)

        def forward_batch(batch, enforce_contracts=True):
            raise ValueError("Stage 4 contract violation: non-finite values")

        trainer = SimpleNamespace(
            model=model,
            runtime_graph=SimpleNamespace(encoder=encoder, stage4_model=stage4),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            scheduler=None,
            device=torch.device("cpu"),
            amp_enabled=False,
            forward_batch=forward_batch,
        )
        cfg = LoopConfig(grad_clip_norm=1.0, amp_enabled=False, amp_dtype=torch.float16, max_consecutive_skips=5)
        with self.assertRaisesRegex(RuntimeError, "Training diverged"):
            train_one_epoch(trainer, [{} for _ in range(20)], cfg)

    def test_progress_line_reports_speed_and_eta(self) -> None:
        import contextlib
        import io

        model = torch.nn.Linear(12, 12)

        def forward_batch(batch, enforce_contracts=True):
            x = torch.randn(1, 20, 12)
            y = model(x)
            return {"loss_total": (y ** 2).mean(), "clean_tensor": x, "reconstructed_tensor": y, "corrupted_tensor": x,
                    "clean_raw_tensor": x, "norm_scale": torch.ones(1, 1, 12), "norm_median": torch.zeros(1, 1, 12)}

        trainer = SimpleNamespace(
            model=model, runtime_graph=SimpleNamespace(encoder=torch.nn.Linear(2, 2), stage4_model=torch.nn.Linear(2, 2)),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01), scheduler=None, device=torch.device("cpu"),
            amp_enabled=False, forward_batch=forward_batch, backward_step=lambda loss: loss.backward(),
            all_trainable_parameters=lambda: list(model.parameters()),
        )
        cfg = LoopConfig(grad_clip_norm=1.0, amp_enabled=False, amp_dtype=torch.float16, verbose_steps=True, log_every_n_steps=2)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            train_one_epoch(trainer, [{} for _ in range(4)], cfg, show_progress=True, total_steps=4, epoch_label="Epoch 1/1")
        lines = [ln for ln in err.getvalue().splitlines() if "Step 2/4" in ln]
        self.assertEqual(len(lines), 1, err.getvalue())
        self.assertRegex(lines[0], r"s/step \| ETA epoch [0-9.]+ min")

    def test_parameters_finite_reports_offender(self) -> None:
        a, b, c = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        trainer = SimpleNamespace(model=a, runtime_graph=SimpleNamespace(encoder=b, stage4_model=c))
        ok, detail = parameters_finite(trainer)
        self.assertTrue(ok)
        with torch.no_grad():
            b.weight[0, 0] = float("nan")
        ok, detail = parameters_finite(trainer)
        self.assertFalse(ok)
        self.assertIn("non-finite parameter", detail)


if __name__ == "__main__":
    unittest.main()
