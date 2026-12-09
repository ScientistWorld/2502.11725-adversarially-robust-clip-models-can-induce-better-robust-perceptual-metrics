#!/bin/bash
# Train slice: score submissions under outputs/ on the visible NIGHTS val split.
#
# Same measurement as the hidden test (eval/train/ mirrors eval/test/).
# Optional arguments are passed to eval/train/evaluate.py:
#   --method NAME   score only this submission (repeatable; default: all)
#   --limit N       use only the first N val triplets (quick development check)
# Writes scoring/scores_train.json. Needs a GPU.

set -e

cd /home/user

python3 eval/train/evaluate.py --output scoring/scores_train.json "$@"
