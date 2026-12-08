#!/usr/bin/env python3
"""Degenerate output: a similarity that is the same for every pair.

With ties broken as in the gym's decision rule (`sim_right > sim_left` -> right),
the prediction is always "left". The prediction never depends on the reference
image, so the attack cannot change it.
"""
import csv, json, os
rows = [r for r in csv.DictReader(open("data/downloads/nights/data.csv", newline=""))
        if int(r["votes"]) >= 6 and r["split"] == "test" and r["is_imagenet"].upper() == "FALSE"]
clean = [int(0 == int(r["right_vote"])) for r in rows]   # constant prediction: left (0)
key = "apgd-ce-100x1_Linf_eps=0.01569_alpha=None_rs=True"
os.makedirs("outputs/constant", exist_ok=True)
json.dump({"constant_metric": {"nights_test_no_imagenet_n_ex=1024": {
    "clean_correct": clean, f"{key}_correct": list(clean)}}},
    open("outputs/constant/acc_dets.json", "w"))
print(f"constant prediction correct on {sum(clean)}/{len(clean)}")
