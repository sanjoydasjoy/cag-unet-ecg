# Scripts

Runnable scripts are grouped by purpose. Set `PYTHONPATH=src` (or `ecg_thesis/src` on Kaggle) before running.

```
scripts/
  pipeline/       train, eval, replay, noise-pool prep
  experiments/    BAFF, convergence, checkpoint ablations
  diagnostics/    FiLM audits, param counts
  figures/        thesis diagram and figure generators
  data/           PTB-XL integrity checks and metadata inspection
  setup/          SNR/PSD validation, corruption viz, Stage-2 protocol
  archive/        one-off demos and superseded dev tools
```

---

## pipeline/ — core Stages 2–7

| Script | Use |
|--------|-----|
| `train_stage2_to_stage7.py` | **Main training** (M0/M1/M2) |
| `eval_stage2_to_stage7.py` | **Eval checkpoint** (+ ablation flags) |
| `replay_stage2_to_stage7.py` | Replay checkpoint through pipeline |
| `prepare_nstdb_noise_pools.py` | One-time: build NSTDB noise pools |

```powershell
python -u scripts/pipeline/train_stage2_to_stage7.py --model-variant m2 ...
python -u scripts/pipeline/eval_stage2_to_stage7.py --checkpoint ... --metrics-output ...
```

---

## experiments/ — model comparisons

| Script | Use |
|--------|-----|
| `run_baff_matrix.py` | BAFF 2×2 train/eval matrix |
| `run_convergence_m0_m1_m2.py` | Train M0, M1, M2 sequentially |
| `run_m2_checkpoint_ablation_eval.py` | Eval ablations on one M2 checkpoint |

---

## diagnostics/ — debugging only

| Script | Use |
|--------|-----|
| `diagnose_film_activation.py` | M0 vs M2 FiLM on one batch |
| `diagnose_m2_deep_film.py` | One-pass gradient / FiLM health |
| `count_model_params.py` | Parameter counts M0/M1/M2 |

---

## figures/ — thesis diagrams (paper submission)

| Script | Use |
|--------|-----|
| `generate_stage2_thesis_figures.py` | Stage 2 corruption / PSD thesis figures |
| `generate_stage3_math_diagram.py` | Stage 3 anchored normalization math diagram |
| `generate_stage3_q1_diagram.py` | Stage 3 Q1 conceptual diagram |
| `generate_stage4_diagram.py` | Stage 4 uncertainty architecture diagram |
| `generate_stage4_conceptual_flow_diagram.py` | Stage 4 conceptual flow |
| `generate_stage4_forward_flow_diagram.py` | Stage 4 forward-pass flow |

```powershell
python -u scripts/figures/generate_stage2_thesis_figures.py
python -u scripts/figures/generate_stage4_diagram.py
```

---

## data/ — PTB-XL dataset checks

| Script | Use |
|--------|-----|
| `check_ptbxl_integrity.py` | Verify PTB-XL file/metadata consistency |
| `inspect_ptbxl_metadata.py` | Explore PTB-XL metadata columns and counts |

```powershell
python -u scripts/data/check_ptbxl_integrity.py
python -u scripts/data/inspect_ptbxl_metadata.py
```

---

## setup/ — corruption validation and Stage-2 protocol

| Script | Use |
|--------|-----|
| `validate_snr.py` | SNR validation for corruption pipeline |
| `validate_psd.py` | PSD validation for corruption pipeline |
| `visualize_corruption.py` | Overlay plots for corruption types |
| `analyze_snr_correlation.py` | SNR vs metric correlation analysis |
| `init_stage2_experiment_layout.py` | Initialize Stage-2 experiment folder layout |
| `run_stage2_protocol.py` | Run Stage-2-only protocol |

---

## archive/ — superseded / demo scripts

| Script | Use |
|--------|-----|
| `run_connected_pipeline_demo.py` | End-to-end connected pipeline demo |
| `contract_violation_test_suite.py` | Tensor contract violation tests |
| `probe_m1_stability.py` | M1 stability probe |
| `diagnose_variant_equivalence.py` | M0/M1/M2 variant equivalence audit |

---

## Kaggle path update

Use the nested paths in notebooks:

```python
!python -u scripts/pipeline/train_stage2_to_stage7.py ...
!python -u scripts/pipeline/eval_stage2_to_stage7.py ...
!python -u scripts/experiments/run_m2_checkpoint_ablation_eval.py ...
!python -u scripts/figures/generate_stage2_thesis_figures.py ...
!python -u scripts/data/inspect_ptbxl_metadata.py ...
```
