"""Evaluate one M2 checkpoint under multiple uncertainty ablation modes (no retraining)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import os
from pathlib import Path


ABLATION_MODES: list[tuple[str, list[str]]] = [
    ("normal", []),
    ("no_u", ["--ablate-u-zero"]),
    ("no_film", ["--ablate-film-off"]),
    ("no_stage6", ["--ablate-stage6-scaling-off"]),
    ("no_all", ["--ablate-all"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M2 checkpoint ablation eval matrix (eval-only).")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    ap.add_argument("--output-dir", type=str, required=True, help="Directory for per-mode JSON + summary")
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--eval-steps", type=int, default=250, help="Match train val steps (500//2=250) if desired")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parents[2]
    eval_script = project_root / "scripts" / "pipeline" / "eval_stage2_to_stage7.py"
    summary_rows: list[dict] = []

    def _child_env() -> dict[str, str]:
        env = os.environ.copy()
        src = str(project_root / "src")
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src if not prev else f"{src}{os.pathsep}{prev}"
        return env

    for name, extra_flags in ABLATION_MODES:
        metrics_path = out_dir / f"eval_{name}.json"
        cmd = [
            sys.executable,
            str(eval_script),
            "--checkpoint", str(ckpt),
            "--mode", str(args.mode),
            "--split", str(args.split),
            "--fs", str(int(args.fs)),
            "--batch-size", str(int(args.batch_size)),
            "--eval-steps", str(int(args.eval_steps)),
            "--seed", str(int(args.seed)),
            "--device", str(args.device),
            "--model-variant", "m2",
            "--metrics-output", str(metrics_path),
            *extra_flags,
        ]
        
        print(f"\n{'=' * 72}\nABLATION EVAL: {name}\n{'=' * 72}")
        print(" ".join(cmd), flush=True)

        subprocess.run(cmd, env=_child_env(), check=True, cwd=str(project_root))

        # Load results
        row = json.loads(metrics_path.read_text(encoding="utf-8"))
        summary_rows.append(
            {
                "ablation": name,
                "test_rmse": row.get("test_rmse"),
                "test_pcc": row.get("test_pcc"),
                "test_prd": row.get("test_prd"),
                "test_loss_total": row.get("test_loss_total"),
                "metrics_json": str(metrics_path.resolve()),
            }
        )

    summary = {
        "checkpoint": str(ckpt),
        "eval_mode": str(args.mode),
        "split": str(args.split),
        "eval_steps": int(args.eval_steps),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "results": summary_rows,
    }
    
    summary_path = out_dir / "ablation_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(f"{'ablation':<12} {'RMSE':>10} {'PCC':>10} {'PRD':>10}")
    for r in summary_rows:
        print(
            f"{r['ablation']:<12} {float(r['test_rmse']):>10.6f} "
            f"{float(r['test_pcc']):>10.6f} {float(r['test_prd']):>10.6f}"
        )
    print(f"\nsaved={summary_path.resolve()}")


if __name__ == "__main__":
    main()