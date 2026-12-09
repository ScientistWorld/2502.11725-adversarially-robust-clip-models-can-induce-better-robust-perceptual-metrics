#!/bin/bash
# Re-run the core reproduction and refresh the train/test scoring split.

set -e

cd /home/user

N_EX="${N_EX:-1024}"
N_ITER="${N_ITER:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
export N_EX N_ITER BATCH_SIZE

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
