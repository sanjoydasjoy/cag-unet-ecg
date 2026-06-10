# SOTA Baselines — Reproducible ECG Denoising Comparison Framework

Publication-safe SOTA baselines for comparison against the M0/M1/M2
failure-aware FiLM reconstruction pipeline (Stages 2–7).

> **Real code only.** No shims, no placeholders, no invented architectures.
> Deep-learning baselines run the *official vendored code + weights*; the
> bandpass baseline is self-contained (no learned parameters).

## Status of the final baseline set

| `--model-type` | Family | Source | Code | Weights | Runnable |
|---|---|---|---|---|---|
| `bandpass` | classical | Butterworth 0.5–40 Hz (SciPy) | self-contained | n/a | ✅ now |
| `descod` | diffusion | Li et al., *DeScoD-ECG*, IEEE JBHI 2023 | official, vendored | **shipped** + retrainable | ✅ now |
| `cbam_dae` | autoencoder | Chorney et al., *CBAM-DAE*, BSPC 2023 | faithful PyTorch port of official Keras | train on Stage-2 | ✅ after training |

## Layout

```
src/sota_baselines/
  base.py               # ECGDenoiserBaseline interface (unified contract)
  factory.py            # name -> baseline (registers ONLY runnable baselines)
  _vendor_adapter.py    # single-lead <-> (B,T,12) shape adapter (no architecture)
  bandpass/filter.py    # classical Butterworth 0.5-40 Hz (SciPy only)
  descod_ecg/
    _vendor/            # OFFICIAL DeScoD repo (gitignored; clone instructions below)
    model_wrapper.py    # imports vendored ConditionalModel+DDPM, loads model.pth
    infer.py            # standalone smoke test
```

## Unified interface

Every baseline subclasses `ECGDenoiserBaseline` and implements:

```python
def denoise(self, x: torch.Tensor) -> torch.Tensor: ...
```

`x` and the return are in the exact space the M-models are scored on:
`(B, T, 12)` time-lead, anchored-normalized Stage-3 signal, 500 Hz, `float32`.
The baseline eval path (`thesis_pipeline/training/loops.py::evaluate_baseline_one_epoch`)
reuses the same Stage-2/Stage-3 corruption and the same `compute_validation_metrics`
as the M-models — apples-to-apples, no pipeline duplication.

## Running

```bash
# classical
python scripts/pipeline/eval_stage2_to_stage7.py --model-type bandpass --mode baseline \
    --split test --metrics-output runs/bandpass.json

# DeScoD-ECG (official + shipped pretrained weights, cross-domain to PTB-XL)
python scripts/pipeline/eval_stage2_to_stage7.py --model-type descod --mode baseline \
    --split test --device cuda --baseline-noise-type 1 --baseline-n-shots 1 \
    --baseline-deviation-note "pretrained QTDB+NSTDB-BW weights (cross-domain)" \
    --metrics-output runs/descod_pretrained.json

# M-model (unchanged)
python scripts/pipeline/eval_stage2_to_stage7.py --model-type m2 --checkpoint runs/m2.pt \
    --mode baseline --split test --metrics-output runs/m2.json
```

## DeScoD-ECG provenance & reproducibility

* Paper: H. Li, G. Ditzler, J. Roveda, A. Li, "DeScoD-ECG: Deep Score-Based
  Diffusion Model for ECG Baseline Wander and Noise Removal," IEEE JBHI, 2023,
  DOI: 10.1109/JBHI.2023.3237712.
* Repo: https://github.com/HuayuLiArizona/Score-based-ECG-Denoising
* Pinned commit: `f32cd5a47bd99e6064a894711af49366e627b748` (branch `main`)
* License: research-use only (Arizona Board of Regents); see `_vendor/LICENSE.txt`.
* Architecture (unchanged, imported from vendored code): `ConditionalModel(feats=80)`
  + conditional `DDPM`, 50 diffusion steps, quadratic β-schedule (`config/base.yaml`).
* Shipped weights: `check_points/noise_type_{1,2}/model.pth` (QTDB beats + NSTDB
  baseline-wander noise; the two checkpoints are the two BW noise splits).

**Vendoring (the `_vendor/` dir is gitignored — re-create it with):**

```bash
git clone https://github.com/HuayuLiArizona/Score-based-ECG-Denoising \
    src/sota_baselines/descod_ecg/_vendor
cd src/sota_baselines/descod_ecg/_vendor
git checkout f32cd5a47bd99e6064a894711af49366e627b748
```

**Documented assumptions / deviations (recorded in metrics JSON `baseline_provenance`):**
* DeScoD pretrained checkpoints are trained on 512-sample windows at **360 Hz**
  (QTDB beats resampled via `Prepare_QTDatabase.py` `newFs=360`; NSTDB BW noise
  at native 360 Hz, indexed in 512-sample chunks — see `data_preparation.py`).
  For pretrained inference we resample per-lead **500→360 Hz** + 512-sample
  segmentation (`SingleLeadSegmentAdapter`). Using shipped weights on PTB-XL
  Stage-3 strips is **cross-domain** — report it as such.
* Two unused imports (`torchsummary`, `leaf_audio_pytorch`) in the vendored
  `denoising_model_small.py` (referenced only in its `__main__` demo) are satisfied
  with lightweight import-time stubs. The model code is not modified.
* For a fully fair arm, retrain DeScoD on this thesis's Stage-2 corruption
  (planned `train_descod.py`, using the vendored `utils.train` + `DDPM`).

## CBAM-DAE provenance & reproducibility (faithful PyTorch port)

The official repo `https://github.com/weschorney/ecgdaecopy` (Chorney et al.,
"Convolutional block attention autoencoder for denoising electrocardiograms",
BSPC 86:105242, 2023) is TensorFlow/Keras, ships no weights, and has no license.
We therefore **port the published architecture** (`AttentionSkipDAE2`)
layer-for-layer into PyTorch (`cbam_dae/model.py`, translated from the official
`utils/dl_models.py` @ commit `ee7a7ef`) and **train it on this thesis's Stage-2
corruption**. The port is a direct translation (not a guess); faithfulness notes
(channels-first, LeakyReLU alpha=0.3, 'same' paddings, transpose padding) are
documented in `cbam_dae/model.py`.

## Training the trainable baselines (fair-comparison arms)

Both trainable baselines learn on the IDENTICAL Stage-2 corruption + Stage-3
normalization as the M-models (via `sota_baselines/training_data.py`).

```bash
# CBAM-DAE (PyTorch port)
python scripts/pipeline/train_cbam_dae.py --mode baseline --epochs 30 --steps 200 \
    --batch-size 8 --device cuda --out runs/cbam_dae_baseline.pt
python scripts/pipeline/eval_stage2_to_stage7.py --model-type cbam_dae --mode baseline \
    --split test --baseline-weights runs/cbam_dae_baseline.pt \
    --metrics-output runs/cbam_dae_baseline_eval.json

# DeScoD retrained on Stage-2 corruption (fair arm; native rate = 500 Hz)
python scripts/pipeline/train_descod.py --mode baseline --epochs 100 --steps 200 \
    --batch-size 8 --device cuda --out runs/descod_baseline.pt
python scripts/pipeline/eval_stage2_to_stage7.py --model-type descod --mode baseline \
    --split test --baseline-weights runs/descod_baseline.pt --baseline-native-fs 500 \
    --baseline-deviation-note "retrained on Stage-2 corruption" \
    --metrics-output runs/descod_retrained_eval.json
```
