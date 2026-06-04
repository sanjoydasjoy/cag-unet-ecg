"""Quick numerical stability probe for M1 vs M0 (few train batches)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead
from thesis_pipeline.training.loops import LoopConfig, train_one_epoch
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def probe_variant(variant: str, steps: int, seed: int) -> dict:
    cfg, paths = load_config()
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    train_df = split_by_official_folds(df)["train"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTaskReconstructionHead(d_model=128, n_leads=12)
    trainer = Stage2ToStage7Trainer.build(
        model=model,
        optimizer=None,
        scheduler=None,
        fs_hz=500.0,
        noise_pools_dir=paths.noise_pools_dir,
        device=device,
        model_variant=variant,
    )

    batches, _ = sample_batches(
        train_df,
        split_name="train",
        ptbxl_root=paths.ptbxl_root,
        fs=500,
        batch_size=1,
        steps=steps,
        base_seed=seed,
        epoch=0,
        mode="baseline",
        stage2_config=cfg.get("corruption", {}).get("baseline"),
    )

    max_loss = 0.0
    bad_forward = 0
    u_max = 0.0
    x_max = 0.0
    for batch in batches:
        try:
            out = trainer.forward_batch(batch, enforce_contracts=True)
            loss = float(out["loss_total"].detach().cpu())
            max_loss = max(max_loss, loss)
            u = out.get("loss_stage4_scout")
            recon = out["reconstructed_tensor"]
            clean = out["clean_tensor"]
            if not bool(torch.isfinite(recon).all().item()):
                bad_forward += 1
        except ValueError:
            bad_forward += 1
            continue
        # peek uncertainty via runtime (one more forward for stats only on last - expensive)
        state = trainer.runtime_graph.run_with_model(
            clean_ecg=batch["clean_ecg"].to(device=trainer.device),
            stage6_model=trainer.model,
            mode=str(batch.get("mode", "baseline")),
            seed=int(batch.get("seed", 0)),
            stage2_config=batch.get("stage2_config"),
            enforce_contracts=True,
        )
        u_t = state.stage4_uncertainty_outputs.uncertainty_maps
        x_t = state.stage3_preprocessed_tensor
        u_max = max(u_max, float(u_t.max().detach().cpu()))
        x_max = max(x_max, float(x_t.abs().max().detach().cpu()))

    loop_cfg = LoopConfig(grad_clip_norm=1.0, amp_enabled=False, amp_dtype=torch.float16, contract_checks=True)
    trainer.optimizer = torch.optim.AdamW(trainer.all_trainable_parameters(), lr=1e-3)
    train_metrics = train_one_epoch(
        trainer=trainer,
        batches=batches,
        loop_cfg=loop_cfg,
        show_progress=False,
        total_steps=len(batches),
        epoch_label=f"probe-{variant}",
    )

    return {
        "variant": variant,
        "steps": steps,
        "max_forward_loss": max_loss,
        "bad_forwards": bad_forward,
        "max_uncertainty_map": u_max,
        "max_abs_stage3": x_max,
        "train_max_step_loss_seen": train_metrics["loss_total"],
        "skipped_batches": int(train_metrics.get("skipped_batches", 0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    for v in ("m0", "m1"):
        r = probe_variant(v, steps=int(args.steps), seed=int(args.seed))
        print(r)


if __name__ == "__main__":
    main()
