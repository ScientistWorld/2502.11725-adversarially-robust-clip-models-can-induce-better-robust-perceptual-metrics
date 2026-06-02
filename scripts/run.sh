#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

N_EX=1024 N_ITER=20 BATCH_SIZE=32 bash scripts/method.sh convnext_base_w-fare
N_EX=1024 N_ITER=20 BATCH_SIZE=32 bash scripts/baseline.sh convnext_base_w
N_EX=1024 N_ITER=20 BATCH_SIZE=32 bash scripts/method.sh convnext_base_w-tecoa
