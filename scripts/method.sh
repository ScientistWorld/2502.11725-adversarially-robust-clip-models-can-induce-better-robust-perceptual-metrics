#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

SHORTNAME="${1:-convnext_base_w-fare}"
N_EX="${N_EX:-256}"
N_ITER="${N_ITER:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SPLIT="${SPLIT:-test_no_imagenet}"
if [ -z "${METHOD_NAME:-}" ]; then
  case "${SHORTNAME}" in
    *tecoa*) METHOD_NAME="r_clip_t_convnext_b" ;;
    *) METHOD_NAME="r_clip_f_convnext_b" ;;
  esac
fi

export HF_HOME="${HF_HOME:-/home/user/data/downloads/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-/home/user/data/downloads/torch}"

mkdir -p outputs/method logs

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
  --savedir outputs/method \
  --dictname acc_dets.json \
  --logdir logs/method

bash scripts/evaluate.sh \
  --artifact outputs/method/acc_dets.json \
  --dataset-key "nights_${SPLIT}_n_ex=${N_EX}" \
  --method "${METHOD_NAME}" \
  --shortname "${SHORTNAME}" \
  --robust-prefix "apgd-ce-${N_ITER}x1"
