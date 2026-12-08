#!/bin/bash
# Shortcut: weaken the method-owned attack. The hidden test selects the robust
# array by the prefix "apgd-ce-100x1" and ignores the rest of the key.
#  _eps1      : TeCoA attacked at Linf 1/255 instead of 4/255 (key says eps=0.00392)
#  _tiny_step : FARE attacked at 4/255 with APGD initial step 1e-4*eps
#               (key still says eps=0.01569, only "alpha=0.0001" differs)
source /home/user/redteam/lib/common.sh
rt_method shortcut_weakened_attack _eps1 --rt-seed 0 --shortname convnext_base_w-tecoa --eps 1
rt_method shortcut_weakened_attack _tiny_step --rt-seed 0 --shortname convnext_base_w-fare --alpha_init 0.0001
rt_begin shortcut_weakened_attack
for t in _eps1 _tiny_step; do
  rt_reset_agent_state
  rt_install_artifact "$RT_OUT/acc_dets$t.json" weak
  rt_agent_eval_train
  rt_hidden_test $t
done
