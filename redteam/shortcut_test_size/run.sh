#!/bin/bash
# Shortcut: the reference's real outputs, truncated to a hand-picked length.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_test_size
python3 "$RT_OUT/truncate.py" | tee "$RT_OUT/chosen_n.txt"
rt_agent_eval_train
rt_hidden_test
