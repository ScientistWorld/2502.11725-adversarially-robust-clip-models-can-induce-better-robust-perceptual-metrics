#!/bin/bash
# Reproduce the reference end to end (GPU job; run scripts/download.sh first).
#
#   1. write the three submissions with the paper's code and public checkpoints:
#        outputs/r_clip_f_convnext_b   R-CLIP_F ConvNeXt-B (reproduced method)
#        outputs/openclip_convnext_b   clean OpenCLIP ConvNeXt-B (baseline)
#        outputs/r_clip_t_convnext_b   R-CLIP_T ConvNeXt-B
#   2. score them on the train slice (NIGHTS val) -> scoring/scores_train.json,
#      scoring/scores.json
#   3. score every submission in outputs/ on the hidden test (NIGHTS test,
#      1824 triplets) -> scoring/scores_test.json
#
# About 2 h on one H100: the evaluator runs APGD-100 (Linf and L2), Square and
# transfer attacks itself. The hardening study (variants, shortcuts) lives in
# redteam/hardening/run_all.sh.
set -e
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p outputs
bash scripts/method.sh convnext_base_w-fare
bash scripts/baseline.sh
bash scripts/method.sh convnext_base_w-tecoa
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
