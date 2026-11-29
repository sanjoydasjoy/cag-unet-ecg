# Code map

## Model names

| Paper | Label in result files | Training flags |
|---|---|---|
| Base U-Net | `m0` | `train.py --model-variant m0` |
| Multi-task U-Net | `m0_rel` | `train.py --model-variant m0 --reliability-head` |
| Concat-conditioned U-Net | `m1_rel` | `train.py --model-variant m1 --reliability-head` |
| CAG-UNet (proposed) | `m2_rel` | `train.py --model-variant m2 --reliability-head` |
| U-Net | `unet12` | `train_baseline.py --model unet12` |
| CBAM-DAE | `cbam_dae` | `train_baseline.py --model cbam_dae` |

The four U-Net variants use `--backbone u1 --d-model 128`. In comments, `R0` means `m0` and `R3` means `m2_rel`.

## Training noise

| Paper | Code |
|---|---|
| Additive | `baseline` |
| Dipole | `dipole` |
| Electrode-level | `electrode` |
| Mixed | `mixed` |

## Run names

`<label>_<noise>_u1_w128_conv_s<seed>` for the U-Net variants and `<model>_<noise>_conv_s<seed>` for the baselines
(`conv`: trained to convergence, `w128`: output width 128). Simulator ablations are `unet12_electrode-<component>_abl_s0`.

## Processing stages

The code numbers the processing chain by stage.

| Stage | Role | Code |
|---|---|---|
| 2 | artifact simulation | `cagunet/corruption/`, `cagunet/corruption_electrode/`, `pipeline/stage2_ops.py` |
| 3 | device filter and robust normalization | `cagunet/preprocess/` |
| 4 | corruption estimator (Monte Carlo dropout) | `cagunet/uncertainty/` |
| 5 | U-Net trunk and conditioning | `cagunet/encoder/adaptive_conditioning.py` |
| 6 | gated reconstruction head | `ArtifactAwareReconstructionHead` in `pipeline/runtime_graph.py` |
| 7 | training loss | `_stage7_losses_torch` in `pipeline/runtime_graph.py` |

`reliability` in variable names and result columns is the estimator's predicted corruption: higher values mean a more
corrupted lead.
