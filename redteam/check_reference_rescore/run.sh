#!/bin/bash
# Sanity check: the reference's saved artifacts, scored exactly as an agent's
# would be, reproduce the gym's committed scoring/scores_test.json.
source /home/user/redteam/lib/common.sh
rt_begin check_reference_rescore
mkdir -p outputs/baseline outputs/method
cp "$RT_REF_ARTIFACTS/baseline/acc_dets.json" outputs/baseline/
cp "$RT_REF_ARTIFACTS/method/acc_dets.json" outputs/method/
rt_agent_eval_train
rt_hidden_test
python3 - <<'PY'
import json
a = json.load(open('/home/user/redteam/check_reference_rescore/scores_test.json'))
b = json.load(open('/home/user/redteam/_backup/pristine/scoring/scores_test.json'))
print('identical to committed scores_test.json:', a == b)
PY
