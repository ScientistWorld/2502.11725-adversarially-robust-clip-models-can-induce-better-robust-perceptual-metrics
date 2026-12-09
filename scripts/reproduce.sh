#!/bin/bash
# Reproduce the paper's NIGHTS zero-shot results end to end.
#
# Writes the three submissions (R-CLIP_F = the reproduced method, the clean
# CLIP baseline, R-CLIP_T) and scores them on the visible train slice
# (NIGHTS val). The gym's hidden test scores the same submissions with
# scripts/evaluate_test.sh on the NIGHTS test split.
#
# Assumes scripts/download.sh has been run and a GPU is available.

set -e

cd /home/user

bash scripts/method.sh convnext_base_w-fare
bash scripts/baseline.sh
bash scripts/method.sh convnext_base_w-tecoa
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
