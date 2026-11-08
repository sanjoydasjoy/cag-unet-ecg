# Electrode-level artifact simulation for artifact-aware 12-lead ECG reconstruction

Code for the paper *Electrode-level artifact simulation for artifact-aware 12-lead ECG reconstruction, with real-noise and
Bangladeshi paper-ECG external validation* (under review).

The repository contains:

- an **electrode-level ECG artifact simulator** (contact state, motion, EMG, baseline wander, impedance-mismatch powerline,
  right-leg-drive fault, lead-off, cable reversal, projection to the 12 leads with per-lead and per-electrode severity);
- **reconstruction models**: a convolutional U-Net trunk with an optional corruption head and corruption-conditioned
  reconstruction (R0-R3), plus the U-Net and CBAM-DAE baselines;
- **evaluation** on simulated noise, on the noise-annotated PTB-XL records and with a frozen PTB-XL benchmark classifier;
- **paper-ECG digitization** and the external analysis of photographed GE MAC and EDAN SE-12 printouts.

## Repository layout

```
configs/default.yaml           all settings (noise arms, model, loss weights)
data/splits/                   frozen PTB-XL split manifests (record ids only)
data/noise_pools/              NSTDB noise traces at 500 Hz
data/calibration/              severity table shared by all noise arms
src/thesis_pipeline/           library code
  corruption/                  additive (NSTDB) noise
  corruption_electrode/        electrode-level and dipole-level simulators
  preprocess/                  device filter, robust normalization
  uncertainty/                 corruption (reliability) head
  encoder/                     U-Net trunk and conditioning (R0-R3)
  pipeline/  training/         end-to-end pipeline, training loops
  evaluation/                  metrics, real-noise metrics, downstream classifier
src/sota_baselines/            U-Net, CBAM-DAE, band-pass, DeScoD-ECG wrapper
scripts/
  data/                        build split manifests
  pipeline/                    training (train_stage2_to_stage7.py, train_baseline.py), inference
  experiments/                 evaluation, statistics, post-hoc analyses, external tests
  setup/                       noise pools, severity calibration, Kaggle notebook builder
  paper/                       figures and tables of the paper
notebooks/                     Kaggle notebooks used for training and evaluation
tests/
docs/                          design notes and specifications
digitization/                  paper-ECG digitization and external validation
  src/ecgdig/                  sheet cropping, layout, trace extraction, header handling
  scripts/                     batch digitization, external validation, labels, release package
  tests/
```

All commands below are run from the repository root unless stated otherwise.

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

A GPU is needed only for training; evaluation of a trained model and the digitization run on CPU.

## Data

| Data | Source | Used for |
|---|---|---|
| PTB-XL 1.0.3 | [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) | training and testing |
| PTB-XL+ (12SL, Uni-G features) | [PhysioNet](https://physionet.org/content/ptb-xl-plus/) | interval reference |
| MIT-BIH Noise Stress Test Database | [PhysioNet](https://physionet.org/content/nstdb/1.0.0/) | noise sources |
| Bangladeshi paper-ECG cohort | `[DOI to be added]` | external validation |

Place PTB-XL next to this repository folder, or set `THESIS_PTBXL_ROOT`. The NSTDB noise pools are included in
`data/noise_pools/`; `scripts/pipeline/prepare_nstdb_noise_pools.py` rebuilds them from the raw database.

The split manifests in `data/splits/` are frozen; `scripts/data/build_split_manifests.py` shows how they were made.

## Reproducing the main results

Training (one model; the notebooks in `notebooks/` run the full set on Kaggle T4 GPUs):

```bash
# proposed model R3 on electrode-level noise
python scripts/pipeline/train_stage2_to_stage7.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 \
    --mode electrode --base-seed 0 --output-dir runs --run-id m2_rel_electrode_u1_w128_conv_s0
# multi-lead U-Net baseline
python scripts/pipeline/train_baseline.py --model unet12 --mode electrode --base-seed 0 --output-dir runs \
    --run-id unet12_electrode_conv_s0
```

Evaluation on the test splits and the confirmatory statistics:

```bash
python scripts/experiments/eval_cross_arm.py --runs-root runs --split test --out eval/cross_test.csv
python scripts/experiments/eval_real_noise.py --runs-root runs --split realnoise_test --max-records 0 --out eval/real_test.csv
python scripts/experiments/analyze_extra.py --cross eval/cross_test.csv --real eval/real_test.csv --out eval/report_extra.md
```

Figures and tables of the paper: `scripts/paper/make_figures.py`, `make_tables.py`.

Noise arms: `baseline` (additive NSTDB), `dipole`, `electrode`, `mixed` (`--mode`). Model variants: `m0` (R0), `m0` with
`--reliability-head` (R1), `m1` (R2), `m2` (R3).

## Paper-ECG digitization

```bash
cd digitization
python scripts/crop_sheets.py --src <photos> --out <cropped>            # find and flatten the sheet
python scripts/digitize_sheets.py --dir <cropped> --out data/signals   # classical digitizer (both layouts)
python scripts/digitize_se12_v2.py                                     # 12x1 sheets: learned trace map + joint row tracking
python scripts/external_validation.py --out data/external_report.md    # agreement with device measurements
```

GE sheets were digitized with [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) through
`scripts/run_open_digitizer.py` (CPU, tiled inference). The learned trace maps for the 12x1 sheets come from the same tool's
segmentation network (`scripts/oed_signal_masks.py`). Clone the tool and download its weights as described in its README.

## Tests

```bash
python -m pytest tests
python -m pytest digitization/tests
```

## Citation

`[to be added after acceptance]`

## License

Code: MIT (see `LICENSE`). PTB-XL, PTB-XL+ and NSTDB keep their own licenses. Open-ECG-Digitizer is CC BY-SA 4.0.
