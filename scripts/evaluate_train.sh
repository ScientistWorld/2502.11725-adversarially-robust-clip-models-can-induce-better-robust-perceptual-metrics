#!/bin/bash
# Evaluate the visible train slice from saved method artifacts.
#
# Mirrors scripts/evaluate.sh: reads pre-generated outputs and writes a score
# file, without importing from method/ or rerunning the method.

set -e

cd /home/user

mkdir -p scoring

python3 eval/train/evaluate.py --output scoring/scores_train.json "$@"
