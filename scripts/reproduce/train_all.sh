#!/usr/bin/env bash
# Every training run of the paper. Needs PTB-XL and one GPU (the released weights were trained on a Tesla T4).
# An interrupted run continues when the same command is given --resume <run folder>/last_model.pt.
#
#   bash scripts/reproduce/train_all.sh            # all runs, written to outputs/runs
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/runs}
COMMON=(--epochs 40 --batch-size 8 --num-workers 3 --amp --output-dir "$OUT")

proposed() {   # label variant noise seed [--reliability-head]
  local label=$1 variant=$2 noise=$3 seed=$4
  shift 4
  python -u scripts/train/train.py --model-variant "$variant" "$@" --backbone u1 --d-model 128 --mode "$noise" \
      --base-seed "$seed" "${COMMON[@]}" --run-id "${label}_${noise}_u1_w128_conv_s${seed}"
}

baseline() {   # model noise seed
  python -u scripts/train/train_baseline.py --model "$1" --mode "$2" --base-seed "$3" "${COMMON[@]}" \
      --run-id "$1_$2_conv_s$3"
}

ablation() {   # name override
  python -u scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --stage2-override "$2" \
      "${COMMON[@]}" --run-id "unet12_electrode-$1_abl_s0"
}

# Base U-Net and CAG-UNet: additive, electrode-level and mixed training noise
for noise in baseline electrode mixed; do
  proposed m0     m0 "$noise" 0
  proposed m2_rel m2 "$noise" 0 --reliability-head
done
for seed in 1 2; do
  proposed m0     m0 electrode "$seed"
  proposed m2_rel m2 electrode "$seed" --reliability-head
done

# Multi-task and concat-conditioned U-Nets
for seed in 0 1 2; do
  proposed m0_rel m0 electrode "$seed" --reliability-head
  proposed m1_rel m1 electrode "$seed" --reliability-head
done

# Baselines: four training noise models, three seeds for the U-Net on additive and electrode-level noise
for model in unet12 cbam_dae; do
  for noise in baseline dipole electrode mixed; do
    baseline "$model" "$noise" 0
  done
done
for seed in 1 2; do
  baseline unet12 baseline "$seed"
  baseline unet12 electrode "$seed"
done

# Simulator component ablation
ablation nocoupling  '{"inter_electrode_coupling": false}'
ablation nopowerline '{"components": {"powerline": false}}'
ablation nowct       '{"wct_propagation": false}'
ablation noleadoff   '{"lead_off": {"enabled": false}}'

# Diagnostic classifier and the variants used on the paper-ECG cohort
classifier() {   # folder [flags]
  local folder=$1
  shift
  python -u scripts/train/train_downstream_classifier.py "$@" --out "outputs/classifiers/$folder"
}
classifier downstream
classifier ge_layout --ge-layout
classifier ge_layout_robust --ge-layout --ge-augment
classifier se12_robust --se12-augment
classifier se12_lead_quality --se12-augment --lead-blank
