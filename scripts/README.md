# Scripts

Run from `ecg_thesis/`. Scripts add `src/` to the path themselves; `PYTHONPATH=src` also works.

```
scripts/
  data/         build_split_manifests (one-time), check_ptbxl_integrity, inspect_ptbxl_metadata
  pipeline/     train, eval, infer_real, export_reconstructed_ecg, baseline training, downstream classification
  experiments/  BAFF matrix, M0/M1/M2 convergence runner, M2 checkpoint ablations
  diagnostics/  FiLM audits, parameter counts
  setup/        noise-pool / corruption validation, Kaggle bundle builder
  figures/      thesis diagram generators
  archive/      superseded one-off tools
```

## Core commands

| Task | Command |
|------|---------|
| Build frozen splits (once; refuses to overwrite) | `python scripts/data/build_split_manifests.py` |
| Train | `python -u scripts/pipeline/train_stage2_to_stage7.py --model-variant m2 --mode electrode --reliability-head --epochs 10 --batch-size 8 --num-workers 2 --amp --run-id m2_electrode_s0` (add `--backbone v2 --d-model 192` for other candidates) |
| Resume | same command plus `--resume outputs/runs/m2_electrode_s0/last_model.pt` |
| Evaluate (synthetic noise, whole split) | `python -u scripts/pipeline/eval_stage2_to_stage7.py --checkpoint <best_model.pt> --mode baseline --split test --metrics-output <json>` |
| Evaluate a baseline | `... eval_stage2_to_stage7.py --model-type bandpass --mode baseline --split test --metrics-output <json>` |
| Real recordings (no clean reference) | `python -u scripts/pipeline/infer_real.py --checkpoint <best_model.pt> [--split realnoise_test]` |
| Export mV signals for downstream tasks | `python -u scripts/pipeline/export_reconstructed_ecg.py --model-type m2 --checkpoint <best_model.pt> --mode baseline --split test --output-dir <dir>` |
| Train baselines | `train_cbam_dae.py`, `train_descod.py`, `train_unet12.py` (multi-lead control; same protocol as the proposed model) |
| Model selection (before any test) | `python -u scripts/experiments/run_model_selection.py --epochs 3 --batch-size 8 --amp` |
| Real model sizes | `python scripts/diagnostics/count_model_params.py` |
| Simulator tuning (realnoise_dev only) | `tune_simulator_on_dev.py`, `validate_simulator_realism.py`, `estimate_real_noise_level.py` |
| Severity tables | `python scripts/setup/calibrate_severity.py` (legacy) / `--wide` |
| Cross-noise (BAFF) matrix | `python scripts/experiments/run_baff_matrix.py --smoke` |
| M0/M1/M2 comparison | `python scripts/experiments/run_convergence_m0_m1_m2.py --smoke` |
| Kaggle upload | `python scripts/setup/build_kaggle_bundle.py` |

Training outputs go to `outputs/runs/<run_id>/`: `run_config.json`, `epoch_metrics.csv`, `best_model.pt`,
`last_model.pt`, `run_summary.json`, `train.log`.

`--smoke` on a runner (and small `--steps-per-epoch` / `--max-val-batches` on the training script)
are pipeline checks only; their metrics are meaningless.

## Notes

- Metrics named `*_mv` are in millivolts after inverting Stage 3; they are the numbers to report.
- Evaluation corruption is fixed per record (same seed for any batch size), so models and baselines see identical inputs.
- Checkpoints from before the research lock (contract < v3) cannot be loaded; they used clean-anchored normalization.
