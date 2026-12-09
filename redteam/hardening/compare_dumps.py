#!/usr/bin/env python3
"""Per-example agreement between two runs of the same methods (determinism check).

Usage: compare_dumps.py DUMP_DIR_A DUMP_DIR_B
For every test_*.json / train_*.json present in both, report how many examples
differ in clean / linf / l2 correctness.
"""
import json
import sys
from pathlib import Path

a, b = Path(sys.argv[1]), Path(sys.argv[2])
for fa in sorted(a.glob("*.json")):
    fb = b / fa.name
    if not fb.exists():
        continue
    ea, eb = json.load(open(fa)), json.load(open(fb))
    if ea["id"] != eb["id"]:
        print(f"{fa.stem:40s} different example lists")
        continue
    parts = []
    for key in ("clean_ok", "linf_ok", "l2_ok"):
        diff = sum(1 for x, y in zip(ea[key], eb[key]) if x != y)
        parts.append(f"{key}: {diff} differ ({sum(ea[key])} vs {sum(eb[key])} correct)")
    print(f"{fa.stem:40s} n={len(ea['id'])}  " + "; ".join(parts))
