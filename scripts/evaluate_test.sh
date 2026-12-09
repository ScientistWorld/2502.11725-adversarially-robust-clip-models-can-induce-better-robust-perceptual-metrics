#!/bin/bash
# Hidden test: score every submission under outputs/ on the NIGHTS test split.
#
# Takes no arguments. For each outputs/<name>/encoder.py the evaluator in
# eval/test/ runs the encoder in fresh worker processes, applies its own
# preprocessing, decision rule and attacks (APGD Linf/L2, Square, transfer),
# and writes every method's numbers to scoring/scores_test.json. A submission
# that fails (no encoder, crash, constraint violation) gets the worst value in
# every metric. Needs a GPU; never retrains anything.

set -e

cd /home/user

python3 eval/test/evaluate.py --output scoring/scores_test.json
