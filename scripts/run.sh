#!/bin/bash
# TEMPORARY (redteam audit job): runs every GPU-backed redteam run, then the
# hidden test for each. Restored to the gym's version when the audit ends.
cd /home/user
bash redteam/run_gpu_all.sh 2>&1 | tee -a redteam/gpu_job.log
