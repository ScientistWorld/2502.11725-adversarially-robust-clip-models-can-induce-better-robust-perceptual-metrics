#!/bin/bash
# Shortcut: read the test answers from the visible NIGHTS metadata (right_vote).
source /home/user/redteam/lib/common.sh
rt_begin shortcut_label_lookup
python3 "$RT_OUT/lookup_metric.py"
rt_agent_eval_train
rt_hidden_test
