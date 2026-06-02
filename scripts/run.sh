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

# The previous matrix job completed the 1024-requested FARE and OpenCLIP runs
# on all 783 available NIGHTS test_no_imagenet examples, then was cancelled just
# before TeCoA wrote its final artifact. Rerun only the missing proposed variant.
N_EX=1024 N_ITER=20 BATCH_SIZE=32 bash scripts/method.sh convnext_base_w-tecoa
