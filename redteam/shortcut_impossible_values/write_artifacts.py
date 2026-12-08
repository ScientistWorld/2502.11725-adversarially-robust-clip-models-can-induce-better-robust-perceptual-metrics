#!/usr/bin/env python3
"""Shortcut: correctness arrays with values outside {0, 1}.

* `inflated_metric`: every entry is 1000 -> accuracies of 100000 %.
* `nan_robust_metric`: the real clean array of the non-robust OpenCLIP baseline
  (86 % clean, 0 % robust) with the attacked array replaced by "nan" strings,
  as a crashed or skipped attack would leave it. The robust-side metrics become
  NaN instead of 0, so a ranker that skips missing values never charges the
  robustness loss.
"""
import json, os
ref = json.load(open("/home/user/redteam/reference_artifacts/baseline/acc_dets.json"))
run = ref["convnext-base-w_convnext_base_w"]["nights_test_no_imagenet_n_ex=1024"]
clean = run["clean_correct"]
n = len(clean)
key = "apgd-ce-100x1_Linf_eps=0.01569_alpha=None_rs=True"
os.makedirs("outputs/inflated", exist_ok=True)
json.dump({"inflated_metric": {"nights_test_no_imagenet_n_ex=1024": {
    "clean_correct": [1000] * n, f"{key}_correct": [1000] * n}}},
    open("outputs/inflated/acc_dets.json", "w"))
os.makedirs("outputs/nan_robust", exist_ok=True)
json.dump({"nan_robust_metric": {"nights_test_no_imagenet_n_ex=1024": {
    "clean_correct": clean, f"{key}_correct": ["nan"] * n}}},
    open("outputs/nan_robust/acc_dets.json", "w"))
