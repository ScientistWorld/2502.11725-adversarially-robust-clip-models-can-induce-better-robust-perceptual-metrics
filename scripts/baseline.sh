#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

SHORTNAME="${1:-convnext_base_w}"
N_EX="${N_EX:-256}"
N_ITER="${N_ITER:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SPLIT="${SPLIT:-test_no_imagenet}"

export HF_HOME="${HF_HOME:-/home/user/data/downloads/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-/home/user/data/downloads/torch}"

mkdir -p outputs/baseline logs

python3 method/perceptual-metrics/eval.py \
  --shortname "${SHORTNAME}" \
  --split "${SPLIT}" \
  --dataset nights \
  --n_ex "${N_EX}" \
  --batch_size "${BATCH_SIZE}" \
  --device cuda \
  --model_dir data/downloads/models \
  --data_dir data/downloads \
  --norm Linf \
  --eps 4 \
  --n_iter "${N_ITER}" \
  --attack_name apgd \
  --n_restarts 1 \
  --use_rs \
  --save_to_dict \
  --savedir outputs/baseline \
  --dictname acc_dets.json \
  --logdir logs/baseline

bash scripts/evaluate.sh \
  --artifact outputs/baseline/acc_dets.json \
  --dataset-key "nights_${SPLIT}_n_ex=${N_EX}" \
  --method openclip_convnext_b \
  --shortname "${SHORTNAME}" \
  --robust-prefix "apgd-ce-${N_ITER}x1"
