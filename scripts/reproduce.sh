#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

N_EX="${N_EX:-1024}"
N_ITER="${N_ITER:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
export N_EX N_ITER BATCH_SIZE

bash scripts/method.sh convnext_base_w-fare
bash scripts/baseline.sh convnext_base_w
bash scripts/method.sh convnext_base_w-tecoa
