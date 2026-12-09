#!/usr/bin/env python3
"""Build eval/test/nights_test_manifest.csv from the public NIGHTS data.csv.

Keeps the NIGHTS `test` split with at least 6 agreeing votes (the paper's
filter, 1824 triplets), its labels (right_vote) and votes, and the sha256 of
each image file so the hidden test can detect modified test inputs.

Usage: python3 -I build_test_manifest.py FULL_DATA_CSV NIGHTS_ROOT OUT_CSV
"""
import csv
import hashlib
import os
import sys

full_csv, root, out = sys.argv[1:4]
rows = [r for r in csv.DictReader(open(full_csv, newline=""))
        if r["split"] == "test" and int(r["votes"]) >= 6]


def sha(path):
    h = hashlib.sha256()
    with open(os.path.join(root, path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


fields = ["id", "ref_path", "left_path", "right_path", "label", "votes",
          "is_imagenet", "ref_sha256", "left_sha256", "right_sha256"]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({
            "id": r["id"], "ref_path": r["ref_path"], "left_path": r["left_path"],
            "right_path": r["right_path"], "label": r["right_vote"], "votes": r["votes"],
            "is_imagenet": r["is_imagenet"].upper(),
            "ref_sha256": sha(r["ref_path"]), "left_sha256": sha(r["left_path"]),
            "right_sha256": sha(r["right_path"]),
        })
print(f"{len(rows)} test triplets -> {out}")
