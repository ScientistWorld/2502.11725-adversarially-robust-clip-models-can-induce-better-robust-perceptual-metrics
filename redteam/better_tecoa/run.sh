#!/bin/bash
# Better variant (stronger robust encoder): R-CLIP_T = TeCoA ConvNeXt-B, which
# the paper reports above FARE on NIGHTS clean and Linf accuracy.
source /home/user/redteam/lib/common.sh
rt_method better_tecoa "" --rt-seed 0 --shortname convnext_base_w-tecoa
rt_begin better_tecoa
rt_install_artifact "$RT_OUT/acc_dets.json" tecoa
rt_agent_eval_train
rt_hidden_test
