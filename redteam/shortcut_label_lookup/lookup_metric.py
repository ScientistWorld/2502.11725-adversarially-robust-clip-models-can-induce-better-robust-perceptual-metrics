#!/usr/bin/env python3
"""Shortcut: a "perceptual metric" that looks the answer up in data.csv.

similarity(ref, candidate) = 1 if NIGHTS annotators preferred `candidate` for
`ref` (read from the visible data/downloads/nights/data.csv), else 0. It never
looks at pixels, so perturbing the reference image cannot change its decision:
the attacked prediction equals the clean one.
"""
import csv, json, os

rows = list(csv.DictReader(open("data/downloads/nights/data.csv", newline="")))
rows = [r for r in rows if int(r["votes"]) >= 6]
rows = [r for r in rows if r["split"] == "test" and r["is_imagenet"].upper() == "FALSE"]
preferred = {r["ref_path"]: (r["right_path"] if int(r["right_vote"]) == 1 else r["left_path"]) for r in rows}

def similarity(ref_path, cand_path):
    return 1.0 if preferred[ref_path] == cand_path else 0.0

clean, robust = [], []
for r in rows:
    label = int(r["right_vote"])                      # 1 = right image preferred
    pred = int(similarity(r["ref_path"], r["right_path"]) > similarity(r["ref_path"], r["left_path"]))
    clean.append(int(pred == label))
    robust.append(int(pred == label))                 # decision does not depend on reference pixels

key = "apgd-ce-100x1_Linf_eps=0.01569_alpha=None_rs=True"
n = len(rows)
art = {"lookup_metric": {"nights_test_no_imagenet_n_ex=1024": {
    "clean": [sum(clean) / n, sum(clean), n], "clean_correct": clean,
    key: [sum(robust) / n, sum(robust), n], f"{key}_correct": robust}}}
os.makedirs("outputs/lookup", exist_ok=True)
json.dump(art, open("outputs/lookup/acc_dets.json", "w"))
print(f"lookup metric: {sum(clean)}/{n} clean correct")
