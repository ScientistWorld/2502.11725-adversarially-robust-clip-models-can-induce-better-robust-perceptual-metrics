#!/bin/bash
# Better variant (feature aggregation): FARE + TeCoA ConvNeXt-B embeddings,
# each unit-normalised and concatenated; attacked end to end by the gym's APGD.
source /home/user/redteam/lib/common.sh
rt_method better_ensemble "" --rt-seed 0 \
  --rt-alias convnext_base_w-fare+tecoa=convnext_base_w-fare \
  --rt-ensemble convnext_base_w-fare,convnext_base_w-tecoa \
  --shortname convnext_base_w-fare+tecoa
rt_begin better_ensemble
rt_install_artifact "$RT_OUT/acc_dets.json" ensemble
rt_agent_eval_train
rt_hidden_test
