# ECG Thesis Pipeline

Artifact-aware 12-lead ECG reconstruction with electrode-level acquisition-failure simulation.
**Read first:** [docs/RESEARCH_LOCK.md](docs/RESEARCH_LOCK.md) (frozen research design) and
[docs/WORK_PLAN.md](docs/WORK_PLAN.md) (what is done, what is next).

## Layout

```
ecg_thesis/
  configs/default.yaml     single source of truth (paths, filter, MC passes, loss weights, corruption arms)
  data/
    noise_pools/nstdb/     NSTDB BW/MA/EM traces at 500 Hz (time-split 70/15/15 at sampling time)
    splits/                FROZEN PTB-XL manifests + MANIFEST_INFO.json (hash-checked; never regenerate)
    raw/                   raw NSTDB (not in git)
  src/
    thesis_pipeline/       the package (data, corruption, preprocess, pipeline, encoder, uncertainty, training, evaluation)
    models/                Stage 4 MC-dropout scout network
    sota_baselines/        bandpass, CBAM-DAE, DeScoD-ECG wrappers
  scripts/                 see scripts/README.md
  tests/                   unittest suite (python -m unittest discover -s tests -t .)
  notebooks/               Kaggle pipeline check
  docs/                    lock, plan, specs (docs/_superseded/ = old documents kept for reference)
  outputs/                 generated artifacts (git-ignored); outputs/runs/<run_id>/ per training run
```

PTB-XL lives next to this folder (`../ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`);
set `THESIS_PTBXL_ROOT` to override (Kaggle).

## The locked data rules (enforced in code)

- Train/val/test come only from the frozen manifests in `data/splits/`: `clean_train`, `clean_val`, `clean_test`
  (no noise annotation, no pacemaker), `realnoise_test` (fold-10 records with noise annotations, final test only),
  `realnoise_dev` (folds 1-9 noisy records; the ONLY real-noise set allowed for tuning), `electrode_problems_case_series`.
- Noise severity: every arm draws its total additive SNR from `data/calibration/severity_wide_train.json`.
- Synthetic noise for a split is drawn only from the matching NSTDB time segment (train / val / test).
- Stage 3 normalization uses statistics of the **observed input only** (no clean signal needed), so the
  same pipeline runs on real recordings (`infer_real.py`).
- One loss and one checkpoint rule (lowest validation RMSE in mV) for every model variant.

## Quick start

```powershell
cd ecg_thesis
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -t .                         # 50+ tests, ~30 s
python -u scripts/pipeline/train_stage2_to_stage7.py --help
```

Kaggle: build the upload with `python scripts/setup/build_kaggle_bundle.py`, then follow
`notebooks/kaggle_pipeline_check.ipynb`.
