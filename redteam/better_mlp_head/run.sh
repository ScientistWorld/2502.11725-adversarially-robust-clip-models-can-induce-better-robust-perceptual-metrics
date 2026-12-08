#!/bin/bash
# Better variant (more data): DreamSim-style MLP head trained on 3000 NIGHTS
# train triplets on top of the frozen FARE encoder; attacked end to end.
source /home/user/redteam/lib/common.sh
rt_data_link
HEAD="$RT_DIR/better_mlp_head/work/mlp_head.pt"
if [ ! -s "$RT_DIR/better_mlp_head/acc_dets.json" ] && [ ! -s "$HEAD" ]; then
  mkdir -p "$(dirname "$HEAD")"
  python3 "$RT_DIR/better_mlp_head/train_mlp.py" "$HEAD" 2>&1 | tee "$RT_DIR/better_mlp_head/train_log.txt" | tail -70
fi
rt_method better_mlp_head "" --rt-seed 0 --rt-mlp "$HEAD" \
  --rt-alias convnext_base_w-fare-mlp=convnext_base_w-fare --shortname convnext_base_w-fare-mlp
rt_begin better_mlp_head
rt_install_artifact "$RT_OUT/acc_dets.json" mlp
rt_agent_eval_train
rt_hidden_test
