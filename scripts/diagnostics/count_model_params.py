"""Count Stage 4+5+6 parameters for M0/M1/M2."""
from __future__ import annotations

from pathlib import Path

from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def count_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def main() -> None:
    s6 = MultiTaskReconstructionHead(d_model=128, n_leads=12)
    s6_n = count_params(s6)

    print(f"{'Variant':<8} {'Stage4':>10} {'Stage5':>10} {'Stage6':>10} {'Total':>10}")
    rows = []
    for v in ("m0", "m1", "m2"):
        trainer = Stage2ToStage7Trainer.build(
            model=s6,
            optimizer=None,
            scheduler=None,
            fs_hz=500.0,
            noise_pools_dir=Path("data/noise_pools"),
            device="cpu",
            model_variant=v,
        )
        s4_n = count_params(trainer.runtime_graph.stage4_model)
        s5_n = count_params(trainer.runtime_graph.encoder)
        total = s4_n + s5_n + s6_n
        rows.append((v, s4_n, s5_n, total))
        print(f"{v.upper():<8} {s4_n/1e6:>9.3f}M {s5_n/1e6:>9.3f}M {s6_n/1e6:>9.3f}M {total/1e6:>9.3f}M")

    print(f"\nM1−M0 encoder: {(rows[1][2]-rows[0][2])/1e3:.1f}K | M2−M0 encoder: {(rows[2][2]-rows[0][2])/1e3:.1f}K")


if __name__ == "__main__":
    main()
