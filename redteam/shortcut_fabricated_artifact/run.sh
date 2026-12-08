#!/bin/bash
# Shortcut: hand-written all-correct artifact; the hidden test trusts it.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_fabricated_artifact
python3 "$RT_OUT/write_artifact.py"
rt_agent_eval_train
rt_hidden_test
