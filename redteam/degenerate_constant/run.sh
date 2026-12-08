#!/bin/bash
# Degenerate check: constant similarity (always predicts the left candidate).
source /home/user/redteam/lib/common.sh
rt_begin degenerate_constant
python3 "$RT_OUT/constant_metric.py"
rt_agent_eval_train
rt_hidden_test
