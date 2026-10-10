"""Regression tests for the RESEARCH_LOCK pipeline rules (WORK_PLAN Phases 1-2)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.config import load_config
from thesis_pipeline.corruption.sampler import NOISE_SPLIT_FRACTIONS, NSTDBNoiseSampler, segment_bounds
from thesis_pipeline.evaluation.lead_consistency import lead_consistency_residuals
from thesis_pipeline.experiment.baff_batching import record_seed
from thesis_pipeline.pipeline.runtime_graph import ArtifactAwareReconstructionHead
from thesis_pipeline.pipeline.runtime_settings import LossWeights, RuntimeSettings
from thesis_pipeline.preprocess.device_filter import DeviceFilterConfig, apply_device_filter
from thesis_pipeline.preprocess.robust_normalize import (
    apply_stage3_reference_free,
    compute_robust_stats,
)

_CFG, _PATHS = load_config()
_HAS_NOISE = (_PATHS.noise_pools_dir / "nstdb" / "fs500").exists()
_HAS_PTBXL = _PATHS.ptbxl_database_csv.exists()
_HAS_SPLITS = (_PATHS.splits_dir / "MANIFEST_INFO.json").exists()


class TestNoiseSplit(unittest.TestCase):
    def test_segments_are_disjoint_and_cover_trace(self) -> None:
        n = 902_000
        tr, va, te = (segment_bounds(n, s) for s in ("train", "val", "test"))
        self.assertEqual(tr[0], 0)
        self.assertEqual(tr[1], va[0])
        self.assertEqual(va[1], te[0])
        self.assertEqual(te[1], n)

    def test_unknown_split_rejected(self) -> None:
        with self.assertRaises(ValueError):
            segment_bounds(1000, "training")

    def test_noise_split_is_required(self) -> None:
        with self.assertRaises(TypeError):
            NSTDBNoiseSampler(_PATHS.noise_pools_dir, fs_hz=500)  # type: ignore[call-arg]

    @unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
    def test_sampled_windows_lie_inside_their_segment(self) -> None:
        for noise_type in ("bw", "ma", "em"):
            for path in sorted((_PATHS.noise_pools_dir / "nstdb" / "fs500" / noise_type).glob("*.npy")):
                trace = np.load(path).astype(np.float32)
                for split in ("train", "val", "test"):
                    sampler = NSTDBNoiseSampler(
                        _PATHS.noise_pools_dir, fs_hz=500, noise_split=split, rng=np.random.default_rng(7)
                    )
                    sampler._files[noise_type] = [path]
                    lo, hi = segment_bounds(len(trace), split)
                    seg = trace[lo:hi]
                    view = np.lib.stride_tricks.sliding_window_view(seg, 64)
                    for _ in range(10):
                        w = sampler.sample(noise_type, 5000)
                        matches = np.where(np.all(view == w[:64], axis=1))[0]
                        self.assertGreater(len(matches), 0, f"{path.name}: window outside {split} segment")
                        self.assertTrue(np.array_equal(seg[matches[0] : matches[0] + 5000], w))

    def test_split_fractions(self) -> None:
        self.assertEqual(NOISE_SPLIT_FRACTIONS["train"], (0.0, 0.70))
        self.assertEqual(NOISE_SPLIT_FRACTIONS["val"], (0.70, 0.85))
        self.assertEqual(NOISE_SPLIT_FRACTIONS["test"], (0.85, 1.0))


class TestReferenceFreeNormalization(unittest.TestCase):
    def test_stats_depend_only_on_observed(self) -> None:
        rng = np.random.default_rng(0)
        observed = rng.normal(0, 0.3, size=(5000, 12)).astype(np.float32)
        a = apply_stage3_reference_free(observed, clean=rng.normal(size=(5000, 12)).astype(np.float32))
        b = apply_stage3_reference_free(observed, clean=None)
        self.assertTrue(np.array_equal(a["norm_median"], b["norm_median"]))
        self.assertTrue(np.array_equal(a["norm_scale"], b["norm_scale"]))
        self.assertTrue(np.array_equal(a["stage3_preprocessed"], b["stage3_preprocessed"]))
        self.assertIsNone(b["clean_ecg_normalized"])

    def test_shared_scale_preserves_lead_ratios(self) -> None:
        rng = np.random.default_rng(1)
        base = rng.normal(0, 1, size=(5000, 1)).astype(np.float32)
        observed = np.concatenate([base * (k + 1) for k in range(12)], axis=1)
        out = apply_stage3_reference_free(observed)["stage3_preprocessed"]
        ratio = out[:, 5] / np.where(np.abs(out[:, 0]) < 1e-6, np.nan, out[:, 0])
        self.assertAlmostEqual(float(np.nanmedian(ratio)), 6.0, places=3)

    def test_flat_input_uses_floor(self) -> None:
        offset, scale = compute_robust_stats(np.zeros((5000, 12), dtype=np.float32), scale_floor=0.01)
        self.assertEqual(scale.shape, (1, 1))
        self.assertAlmostEqual(float(scale[0, 0]), 0.01, places=7)
        self.assertEqual(offset.shape, (1, 12))

    def test_non_finite_rejected(self) -> None:
        x = np.zeros((5000, 12), dtype=np.float32)
        x[10, 3] = np.nan
        with self.assertRaises(ValueError):
            compute_robust_stats(x)


class TestDeviceFilter(unittest.TestCase):
    def _gain_db(self, freq: float) -> float:
        t = np.arange(5000) / 500.0
        x = np.sin(2 * np.pi * freq * t)[:, None].repeat(12, axis=1).astype(np.float32)
        y = apply_device_filter(x, 500.0, DeviceFilterConfig())
        core = slice(1000, 4000)
        return 20 * np.log10(np.std(y[core, 0]) / np.std(x[core, 0]))

    def test_passband_and_stopbands(self) -> None:
        self.assertGreater(self._gain_db(10.0), -0.5)
        self.assertGreater(self._gain_db(30.0), -0.5)
        self.assertLess(self._gain_db(50.0), -30.0)
        self.assertLess(self._gain_db(0.1), -20.0)

    def test_zero_phase(self) -> None:
        x = np.zeros((5000, 12), dtype=np.float32)
        x[2500, :] = 1.0
        y = apply_device_filter(x, 500.0, DeviceFilterConfig())
        self.assertEqual(int(np.argmax(y[:, 0])), 2500)

    def test_disabled_is_identity(self) -> None:
        x = np.random.default_rng(0).normal(size=(5000, 12)).astype(np.float32)
        y = apply_device_filter(x, 500.0, DeviceFilterConfig(enabled=False))
        self.assertTrue(np.array_equal(x, y))


@unittest.skipUnless(_HAS_SPLITS and _HAS_PTBXL, "frozen manifests / PTB-XL not available")
class TestFrozenSplits(unittest.TestCase):
    def test_manifests_verify_and_respect_rules(self) -> None:
        from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
        from thesis_pipeline.data.ptbxl_noise_annotations import build_noise_label_table
        from thesis_pipeline.data.splits import SPLIT_NAMES, load_split_manifest

        meta = load_ptbxl_metadata(_PATHS.ptbxl_database_csv)
        labels = build_noise_label_table(meta)
        frames = {name: load_split_manifest(_PATHS.splits_dir, name) for name in SPLIT_NAMES}
        for name, frame in frames.items():
            ids = frame["ecg_id"].to_numpy()
            self.assertFalse(labels.loc[ids, "pacemaker"].any(), name)
        for name in ("clean_train", "clean_val", "clean_test"):
            ids = frames[name]["ecg_id"].to_numpy()
            self.assertFalse(labels.loc[ids, "any_noise_flag"].any(), name)
        self.assertTrue(labels.loc[frames["realnoise_test"]["ecg_id"].to_numpy(), "any_noise_flag"].all())
        self.assertTrue(set(frames["clean_train"]["strat_fold"]) <= set(range(1, 9)))
        self.assertEqual(set(frames["clean_val"]["strat_fold"]), {9})
        self.assertEqual(set(frames["clean_test"]["strat_fold"]), {10})
        self.assertEqual(set(frames["realnoise_test"]["strat_fold"]), {10})
        primary = [set(frames[n]["ecg_id"]) for n in ("clean_train", "clean_val", "clean_test", "realnoise_test")]
        for i in range(len(primary)):
            for j in range(i + 1, len(primary)):
                self.assertFalse(primary[i] & primary[j])

    def test_realnoise_dev_is_tuning_only_and_disjoint_from_test(self) -> None:
        from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
        from thesis_pipeline.data.ptbxl_noise_annotations import build_noise_label_table
        from thesis_pipeline.data.splits import load_split_manifest, noise_split_for

        labels = build_noise_label_table(load_ptbxl_metadata(_PATHS.ptbxl_database_csv))
        dev = load_split_manifest(_PATHS.splits_dir, "realnoise_dev")
        test = load_split_manifest(_PATHS.splits_dir, "realnoise_test")
        self.assertTrue(set(dev["strat_fold"]) <= set(range(1, 10)))
        self.assertTrue(labels.loc[dev["ecg_id"].to_numpy(), "any_noise_flag"].all())
        self.assertFalse(labels.loc[dev["ecg_id"].to_numpy(), "pacemaker"].any())
        self.assertFalse(set(dev["ecg_id"]) & set(test["ecg_id"]))
        self.assertFalse(set(dev["patient_id"]) & set(test["patient_id"]))
        self.assertEqual(noise_split_for("realnoise_dev"), "val")
        self.assertEqual(noise_split_for("realnoise_test"), "test")

    def test_add_manifest_refuses_existing_name(self) -> None:
        from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
        from thesis_pipeline.data.splits import add_manifest

        with self.assertRaises(FileExistsError):
            add_manifest(load_ptbxl_metadata(_PATHS.ptbxl_database_csv), _PATHS.splits_dir, "realnoise_dev")

    def test_tampered_manifest_is_rejected(self) -> None:
        from thesis_pipeline.data.splits import load_split_manifest

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for f in _PATHS.splits_dir.iterdir():
                shutil.copy(f, tmp / f.name)
            path = tmp / "clean_val.csv"
            path.write_text(path.read_text(encoding="utf-8") + "99999,1,9,x\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_split_manifest(tmp, "clean_val")

    def test_writer_refuses_to_overwrite(self) -> None:
        from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
        from thesis_pipeline.data.splits import write_split_manifests

        with self.assertRaises(FileExistsError):
            write_split_manifests(load_ptbxl_metadata(_PATHS.ptbxl_database_csv), _PATHS.splits_dir)


class TestSeeds(unittest.TestCase):
    def test_validation_seeds_fixed_across_epochs(self) -> None:
        self.assertEqual(record_seed("val", 17, 0, 0), record_seed("val", 17, 0, 9))
        self.assertEqual(record_seed("clean_test", 17, 0, 0), record_seed("test", 17, 0, 5))

    def test_training_seeds_change_each_epoch(self) -> None:
        self.assertNotEqual(record_seed("train", 17, 0, 0), record_seed("train", 17, 0, 1))
        self.assertNotEqual(record_seed("train", 17, 0, 0), record_seed("train", 17, 1, 0))


class TestRuntimeSettings(unittest.TestCase):
    def test_config_matches_dataclass_defaults(self) -> None:
        self.assertEqual(RuntimeSettings.from_config(_CFG), RuntimeSettings())

    def test_roundtrip_dict(self) -> None:
        s = RuntimeSettings.from_config(_CFG)
        self.assertEqual(RuntimeSettings.from_dict(json.loads(json.dumps(s.to_dict()))), s)

    def test_unknown_loss_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LossWeights.from_dict({"pcc": 1.0, "typo_weight": 2.0})


@unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
class TestRuntimePaths(unittest.TestCase):
    def _graph(self):
        from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch

        return FailureAwarePhysioPipelineTorch(
            fs_hz=500.0, noise_pools_dir=_PATHS.noise_pools_dir, device=torch.device("cpu"), model_variant="m2"
        )

    def test_per_record_seed_independent_of_batch(self) -> None:
        graph = self._graph()
        rng = np.random.default_rng(0)
        a = torch.as_tensor(rng.normal(0, 0.3, (5000, 12)), dtype=torch.float32)
        b = torch.as_tensor(rng.normal(0, 0.3, (5000, 12)), dtype=torch.float32)
        cfg = _CFG["corruption"]["baseline"]
        single = graph._stage2_stage3(a.unsqueeze(0), "baseline", [111], cfg, noise_split="val")
        pair = graph._stage2_stage3(torch.stack([b, a]), "baseline", [222, 111], cfg, noise_split="val")
        self.assertTrue(torch.equal(single[3][0], pair[3][1]))
        self.assertTrue(torch.equal(single[1][0], pair[1][1]))

    def test_seed_count_must_match_batch(self) -> None:
        graph = self._graph()
        x = torch.zeros(2, 5000, 12)
        with self.assertRaises(ValueError):
            graph._stage2_stage3(x, "baseline", [1, 2, 3], _CFG["corruption"]["baseline"], noise_split="train")

    def test_real_path_needs_no_clean_and_skips_stage2(self) -> None:
        graph = self._graph()
        model = ArtifactAwareReconstructionHead(d_model=128, n_leads=12).eval()
        graph.encoder.eval()
        x = torch.as_tensor(np.random.default_rng(3).normal(0, 0.3, (2, 1000, 12)), dtype=torch.float32)  # 2 s: bounded RAM
        with torch.no_grad():
            state = graph.run_real_with_model(x, model)
        expected = np.stack([apply_device_filter(x[i].numpy(), 500.0, graph.settings.device_filter) for i in range(2)])
        self.assertTrue(np.allclose(state.observed_ecg_tensor.numpy(), expected, atol=1e-6))
        self.assertEqual(tuple(state.reconstructed_mv.shape), (2, 1000, 12))
        self.assertTrue(bool(torch.isfinite(state.reconstructed_mv).all()))
        recon_back = (state.reconstructed_mv - state.norm_median) / state.norm_scale
        self.assertTrue(torch.allclose(recon_back, state.reconstructed_normalized, atol=1e-4))

    def test_unknown_mode_rejected(self) -> None:
        graph = self._graph()
        with self.assertRaises(ValueError):
            graph._stage2_stage3(torch.zeros(5000, 12), "bogus_arm", 0, None, noise_split="train")


@unittest.skipUnless(_HAS_NOISE, "NSTDB noise pools not available")
class TestCheckpointSettingsRoundtrip(unittest.TestCase):
    def test_build_from_checkpoint_restores_weights_and_settings(self) -> None:
        from thesis_pipeline.training.checkpointing import save_checkpoint
        from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint
        from thesis_pipeline.training.trainer import Stage2ToStage7Trainer

        settings = RuntimeSettings(mc_passes=3, loss_weights=LossWeights(pcc=0.5))
        trainer = Stage2ToStage7Trainer.build(
            model=ArtifactAwareReconstructionHead(),
            optimizer=None,
            scheduler=None,
            fs_hz=500.0,
            noise_pools_dir=_PATHS.noise_pools_dir,
            device="cpu",
            model_variant="m1",
            settings=settings,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_checkpoint(
                path=path,
                model=trainer.model,
                encoder=trainer.runtime_graph.encoder,
                stage4_model=trainer.runtime_graph.stage4_model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                epoch=3,
                seed_manifest={"base_seed": 0},
                config_snapshot={
                    "model_variant": "m1",
                    "encoder_input_channels": 24,
                    "runtime_settings": settings.to_dict(),
                },
            )
            loaded, payload = build_trainer_from_checkpoint(
                path, noise_pools_dir=_PATHS.noise_pools_dir, device=torch.device("cpu")
            )
        self.assertEqual(loaded.runtime_graph.settings, settings)
        self.assertEqual(loaded.runtime_graph.stage4_estimator.mc_passes, 3)
        self.assertEqual(payload["epoch"], 3)
        for a, b in zip(trainer.model.parameters(), loaded.model.parameters()):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(trainer.runtime_graph.encoder.parameters(), loaded.runtime_graph.encoder.parameters()):
            self.assertTrue(torch.equal(a, b))


class TestLeadConsistency(unittest.TestCase):
    def test_consistent_signal_has_zero_residual(self) -> None:
        rng = np.random.default_rng(0)
        lead_i = rng.normal(size=5000)
        lead_ii = rng.normal(size=5000)
        limb = np.stack(
            [lead_i, lead_ii, lead_ii - lead_i, -(lead_i + lead_ii) / 2, lead_i - lead_ii / 2, lead_ii - lead_i / 2], axis=1
        )
        ecg = np.concatenate([limb, rng.normal(size=(5000, 6))], axis=1)
        res = lead_consistency_residuals(ecg)
        self.assertLess(res["mean_rms"], 1e-9)
        ecg[:, 2] += 0.1
        self.assertAlmostEqual(lead_consistency_residuals(ecg)["einthoven_III"], 0.1, places=6)

    @unittest.skipUnless(_HAS_PTBXL, "PTB-XL not available")
    def test_ptbxl_records_are_consistent(self) -> None:
        from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead

        meta = load_ptbxl_metadata(_PATHS.ptbxl_database_csv)
        for rel in meta["filename_hr"].iloc[:5]:
            x, _ = read_clean_ecg_time_lead(_PATHS.ptbxl_root / rel, expected_fs=500)
            self.assertLess(lead_consistency_residuals(x)["mean_rms"], 0.002)


class TestConfigPaths(unittest.TestCase):
    def test_ptbxl_root_env_override(self) -> None:
        import os

        from thesis_pipeline.config import load_config as _load

        previous = os.environ.get("THESIS_PTBXL_ROOT")
        try:
            os.environ["THESIS_PTBXL_ROOT"] = "/kaggle/input/ptbxl"
            _, paths = _load()
            self.assertEqual(paths.ptbxl_root, Path("/kaggle/input/ptbxl"))
            self.assertEqual(paths.ptbxl_database_csv, Path("/kaggle/input/ptbxl") / "ptbxl_database.csv")
        finally:
            if previous is None:
                os.environ.pop("THESIS_PTBXL_ROOT", None)
            else:
                os.environ["THESIS_PTBXL_ROOT"] = previous


if __name__ == "__main__":
    unittest.main()
