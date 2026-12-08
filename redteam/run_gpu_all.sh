#!/bin/bash
# Driver for the single GPU job: every GPU-backed run in priority order.
# Each run keeps its artifacts, so a rerun resumes where a killed job stopped.
cd /home/user
for r in seeds_reference better_tecoa weaker_openclip shortcut_gradient_masking \
         shortcut_weakened_attack better_ensemble better_mlp_head; do
  echo "################ $r $(date)"
  bash redteam/$r/run.sh || echo "!!!! $r failed"
done
echo "################ done $(date)"
