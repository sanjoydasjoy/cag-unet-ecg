from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

MODELS = ("m0", "m1", "m2", "descod", "cbam", "bandpass")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _python_env() -> dict[str, str]:
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    src = str(_project_root() / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src if not prev else f"{src}{__import__('os').pathsep}{prev}"
    return env


def _run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(_project_root()), env=_python_env(), check=True)


def _model_kind(model: str) -> str:
    return {
        "m0": "m0",
        "m1": "m1",
        "m2": "m2",
        "descod": "descod",
        "cbam": "cbam_dae",
        "bandpass": "bandpass",
    }[model]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run train -> eval -> export -> classify -> report for a thesis model")
    ap.add_argument("--model", choices=list(MODELS), default="m2")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--mode", choices=["baseline", "latent", "dipole", "electrode"], default="baseline")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-root", type=str, default=None)
    args = ap.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_root) if args.output_root else _project_root() / "outputs" / "full_experiment" / timestamp
    out_root.mkdir(parents=True, exist_ok=True)

    models = MODELS if args.run_all else (args.model,)
    reports: list[dict[str, object]] = []

    for model in models:
        model_dir = out_root / model
        model_dir.mkdir(parents=True, exist_ok=True)
        eval_dir = model_dir / "evaluation"
        export_dir = model_dir / "exports"
        clf_dir = model_dir / "classification"
        eval_dir.mkdir(parents=True, exist_ok=True)
        export_dir.mkdir(parents=True, exist_ok=True)
        clf_dir.mkdir(parents=True, exist_ok=True)

        model_kind = _model_kind(model)
        checkpoint_path = None
        train_metrics_path = None

        if model in {"m0", "m1", "m2"}:
            train_dir = model_dir / "training"
            train_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_dir = train_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            train_metrics_path = train_dir / "train_metrics.json"
            train_cmd = [
                sys.executable,
                str(_project_root() / "scripts" / "pipeline" / "train_stage2_to_stage7.py"),
                "--mode",
                args.mode,
                "--fs",
                str(int(args.fs)),
                "--seed",
                str(int(args.seed)),
                "--device",
                str(args.device),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--metrics-json",
                str(train_metrics_path),
                "--run-id",
                f"{model}_{args.mode}",
                "--model-variant",
                model,
            ]
            _run(train_cmd)
            checkpoint_path = checkpoint_dir / "best_model.pt"
        elif model == "descod":
            train_dir = model_dir / "training"
            train_dir.mkdir(parents=True, exist_ok=True)
            final_checkpoint_path = train_dir / "descod.pt"
            checkpoint_path = train_dir / "best_model.pt"
            train_cmd = [
                sys.executable,
                str(_project_root() / "scripts" / "pipeline" / "train_descod.py"),
                "--mode",
                args.mode,
                "--fs",
                str(int(args.fs)),
                "--device",
                str(args.device),
                "--out",
                str(final_checkpoint_path),
                "--checkpoint-dir",
                str(train_dir),
                "--metrics-json",
                str(train_dir / "train_metrics.json"),
                "--run-id",
                f"{model}_{args.mode}",
            ]
            _run(train_cmd)
        elif model == "cbam":
            train_dir = model_dir / "training"
            train_dir.mkdir(parents=True, exist_ok=True)
            final_checkpoint_path = train_dir / "cbam_dae.pt"
            checkpoint_path = train_dir / "best_model.pt"
            train_cmd = [
                sys.executable,
                str(_project_root() / "scripts" / "pipeline" / "train_cbam_dae.py"),
                "--mode",
                args.mode,
                "--fs",
                str(int(args.fs)),
                "--device",
                str(args.device),
                "--out",
                str(final_checkpoint_path),
                "--checkpoint-dir",
                str(train_dir),
                "--metrics-json",
                str(train_dir / "train_metrics.json"),
                "--run-id",
                f"{model}_{args.mode}",
            ]
            _run(train_cmd)

        eval_json = eval_dir / f"{model}_test_metrics.json"
        eval_cmd = [
            sys.executable,
            str(_project_root() / "scripts" / "pipeline" / "eval_stage2_to_stage7.py"),
            "--model-type",
            model_kind,
            "--mode",
            args.mode,
            "--split",
            args.split,
            "--fs",
            str(int(args.fs)),
            "--seed",
            str(int(args.seed)),
            "--device",
            str(args.device),
            "--metrics-output",
            str(eval_json),
        ]
        if model in {"m0", "m1", "m2"}:
            eval_cmd.extend(["--checkpoint", str(checkpoint_path), "--model-variant", model])
        elif model == "descod":
            eval_cmd.extend(["--baseline-weights", str(checkpoint_path), "--baseline-native-fs", "500"])
        elif model == "cbam":
            eval_cmd.extend(["--baseline-weights", str(checkpoint_path)])
        _run(eval_cmd)

        export_train = export_dir / f"{model}_{args.mode}_train_reconstructed_ecg.npz"
        export_test = export_dir / f"{model}_{args.mode}_test_reconstructed_ecg.npz"
        export_common = [
            sys.executable,
            str(_project_root() / "scripts" / "pipeline" / "export_reconstructed_ecg.py"),
            "--model-type",
            model_kind,
            "--mode",
            args.mode,
            "--fs",
            str(int(args.fs)),
            "--device",
            str(args.device),
            "--seed",
            str(int(args.seed)),
        ]
        if model in {"m0", "m1", "m2"}:
            export_common.extend(["--checkpoint", str(checkpoint_path)])
        elif model == "descod":
            export_common.extend(["--baseline-weights", str(checkpoint_path), "--baseline-native-fs", "500"])
        elif model == "cbam":
            export_common.extend(["--baseline-weights", str(checkpoint_path)])

        _run([*export_common, "--split", "train", "--output-dir", str(export_dir)])
        _run([*export_common, "--split", args.split, "--output-dir", str(export_dir)])

        train_npz = export_dir / f"{model_kind}_train_reconstructed_ecg.npz"
        test_npz = export_dir / f"{model_kind}_{args.split}_reconstructed_ecg.npz"
        clf_train_cmd = [
            sys.executable,
            str(_project_root() / "scripts" / "pipeline" / "run_downstream_classification.py"),
            "--mode",
            "train",
            "--model",
            model,
            "--split",
            "train",
            "--data",
            str(train_npz),
            "--artifact-dir",
            str(clf_dir),
        ]
        clf_eval_cmd = [
            sys.executable,
            str(_project_root() / "scripts" / "pipeline" / "run_downstream_classification.py"),
            "--mode",
            "eval",
            "--model",
            model,
            "--split",
            args.split,
            "--data",
            str(train_npz),
            "--eval-data",
            str(test_npz),
            "--artifact-dir",
            str(clf_dir),
        ]
        _run(clf_train_cmd)
        _run(clf_eval_cmd)

        eval_metrics = json.loads(eval_json.read_text(encoding="utf-8"))
        clf_metrics = json.loads((clf_dir / "classification_metrics.json").read_text(encoding="utf-8"))
        export_manifest = json.loads((export_dir / f"{model_kind}_{args.split}_reconstructed_ecg.json").read_text(encoding="utf-8"))
        report = {
            "model": model,
            "model_kind": model_kind,
            "split": args.split,
            "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path else None,
            "evaluation": eval_metrics,
            "classification": clf_metrics,
            "export": export_manifest,
            "train_metrics_json": str(train_metrics_path.resolve()) if train_metrics_path else None,
        }
        report_path = model_dir / "final_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)

    if args.run_all:
        aggregate_path = out_root / "final_report_all.json"
        aggregate_path.write_text(json.dumps({"reports": reports}, indent=2), encoding="utf-8")
        print(aggregate_path)
    else:
        print((out_root / models[0] / "final_report.json").resolve())


if __name__ == "__main__":
    main()
