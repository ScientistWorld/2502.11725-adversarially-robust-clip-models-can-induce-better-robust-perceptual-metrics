#!/bin/bash
# Standard evaluation: score submissions on the visible train slice.
#
# SELF-CONTAINED: uses only eval/train/ (never imports method/). A submission
# is a directory outputs/<name>/ with an encoder.py defining
# load_encoder(device) -> callable mapping images [B,3,224,224] in [0,1] to
# embeddings [B,D] (see briefing/evaluation.md). The evaluator computes the
# cosine-similarity 2AFC decisions and runs the attacks itself.
#
# Usage:
#   bash scripts/evaluate.sh                    # every outputs/<name>/
#   bash scripts/evaluate.sh --method NAME      # one submission
#   bash scripts/evaluate.sh --limit 256        # quick check on 256 triplets
#
# Writes scoring/scores.json (same contract as scores_train.json).

set -e

cd /home/user

mkdir -p scoring

python3 eval/train/evaluate.py --output scoring/scores.json "$@"
