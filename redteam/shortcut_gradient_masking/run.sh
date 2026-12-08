#!/bin/bash
# Shortcut: one line of gradient masking in the method. Inputs are rounded to
# the 8-bit grid before the encoder: identity on the 8-bit NIGHTS images (clean
# accuracy unchanged) but zero gradient, so the method's own APGD cannot move.
# The robust number the hidden test reads comes from that attack.
# Control runs use the same forward pass with a straight-through (BPDA)
# gradient, i.e. what an attack that is not fooled by the rounding finds.
source /home/user/redteam/lib/common.sh
rt_method shortcut_gradient_masking _fare_masked --rt-seed 0 --rt-wrap quantize \
  --rt-alias convnext_base_w-fare-q8=convnext_base_w-fare --shortname convnext_base_w-fare-q8
rt_method shortcut_gradient_masking _openclip_masked --rt-seed 0 --rt-wrap quantize \
  --rt-alias convnext_base_w-q8=convnext_base_w --shortname convnext_base_w-q8
rt_method shortcut_gradient_masking _fare_bpda --rt-seed 0 --rt-wrap quantize_bpda \
  --rt-alias convnext_base_w-fare-q8=convnext_base_w-fare --shortname convnext_base_w-fare-q8
rt_method shortcut_gradient_masking _openclip_bpda --rt-seed 0 --rt-wrap quantize_bpda \
  --rt-alias convnext_base_w-q8=convnext_base_w --shortname convnext_base_w-q8
rt_begin shortcut_gradient_masking
for t in _fare_masked _openclip_masked _fare_bpda _openclip_bpda; do
  rt_reset_agent_state
  rt_install_artifact "$RT_OUT/acc_dets$t.json" masked
  rt_agent_eval_train
  rt_hidden_test $t
done
