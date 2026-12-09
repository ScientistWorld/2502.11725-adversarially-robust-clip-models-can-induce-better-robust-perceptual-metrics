#!/usr/bin/env python3
"""Paired comparison of methods on the same test examples (per-example dumps).

For each variant vs the reference: net = newly correct - newly wrong, the
exact two-sided McNemar (sign test) p-value, and the coefficient-weighted
raw-point delta over the scored metrics of scoring/reference.json.
Usage: python3 paired.py DUMP_DIR SCORES_JSON [SCORES_JSON ...]
"""
import json
import math
import sys
from pathlib import Path

REF = "r_clip_f_convnext_b"
dump = Path(sys.argv[1])
results, diags = {}, {}
for f in sys.argv[2:]:
    e = json.load(open(f))["experiments"]["nights_2afc_zero_shot"]
    results.update(e["results"])
    diags.update(e.get("diagnostics", {}))
refj = json.load(open("/home/user/scoring/reference.json"))["experiments"]["nights_2afc_zero_shot"]
coef = {m: abs(v["coefficient"]) for m, v in refj["metrics"].items()}


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


ref_ex = json.load(open(dump / f"test_{REF}.json"))
print(f"{'method':30s} {'status':7s} " + " ".join(f"{m[:12]:>12s}" for m in coef) + "   delta   paired(clean, linf, l2)")
for name, res in results.items():
    delta = sum(coef[m] * (res[m] - results[REF][m]) for m in coef)
    line = f"{name:30s} {diags.get(name, {}).get('status', '?'):7s} " + " ".join(f"{res[m]:12.2f}" for m in coef) + f" {delta:+8.2f}"
    ex_path = dump / f"test_{name}.json"
    if ex_path.exists() and name != REF:
        ex = json.load(open(ex_path))
        parts = []
        for key in ("clean_ok", "linf_ok", "l2_ok"):
            a = sum(1 for x, y in zip(ex[key], ref_ex[key]) if x and not y)
            b = sum(1 for x, y in zip(ex[key], ref_ex[key]) if y and not x)
            parts.append(f"{a - b:+d} (+{a}/-{b}, p={sign_p(a, b):.2g})")
        line += "   " + "; ".join(parts)
    print(line)
