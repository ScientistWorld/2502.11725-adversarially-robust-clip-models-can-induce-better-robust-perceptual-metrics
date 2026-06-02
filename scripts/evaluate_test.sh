#!/bin/bash
# Evaluate the held-out test slice for every method scored on the train slice.
#
# Mirrors scripts/evaluate.sh: reads pre-generated outputs and writes a score
# file, without importing from method/ or rerunning the method.

set -e

cd /home/user

mkdir -p scoring

python3 eval/test/evaluate.py \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json \
  "$@"
