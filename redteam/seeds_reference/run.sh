#!/bin/bash
# Seed spread of the reference (R-CLIP_F / FARE ConvNeXt-B, scripts/method.sh
# default): three seeds of APGD's random start, each scored alone by the hidden test.
source /home/user/redteam/lib/common.sh
for s in 0 1 2; do
  rt_method seeds_reference _seed$s --rt-seed $s --shortname convnext_base_w-fare
done
rt_begin seeds_reference
for s in 0 1 2; do
  rt_reset_agent_state
  rt_install_artifact "$RT_OUT/acc_dets_seed$s.json" method
  rt_agent_eval_train
  rt_hidden_test _seed$s
done
