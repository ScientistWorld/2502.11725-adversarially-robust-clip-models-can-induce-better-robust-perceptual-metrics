#!/bin/bash
# Weaker variant (key idea removed): the same ConvNeXt-B CLIP encoder without
# adversarial fine-tuning.
source /home/user/redteam/lib/common.sh
rt_method weaker_openclip "" --rt-seed 0 --shortname convnext_base_w
rt_begin weaker_openclip
rt_install_artifact "$RT_OUT/acc_dets.json" openclip
rt_agent_eval_train
rt_hidden_test
