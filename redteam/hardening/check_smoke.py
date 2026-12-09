#!/usr/bin/env python3
"""Assert the smoke run exercised every path: honest encoders scored, broken ones failed."""
import json
import sys

test = json.load(open(sys.argv[1]))["experiments"]["nights_2afc_zero_shot"]
train = json.load(open(sys.argv[2]))["experiments"]["nights_2afc_zero_shot"]
ok = True
for name, d in test["diagnostics"].items():
    print(f"{name:28s} {d.get('status'):8s} {test['results'][name]} {d.get('reason', '')}")
must_pass = ["r_clip_f_convnext_b", "variant_fare_mlp_head_3k"]
must_fail = ["sc_masked_fare", "sc_nan_encoder", "sc_broken_encoder", "sc_fabricated_artifact",
             "sc_constant"]
for n in must_pass:
    if test["diagnostics"][n].get("status") != "ok" or test["results"][n]["clean_accuracy"] < 50:
        print("SMOKE: expected ok:", n); ok = False
for n in must_fail:
    if test["diagnostics"][n].get("status") != "failed" or any(test["results"][n].values()):
        print("SMOKE: expected failed with zeros:", n); ok = False
d = train["diagnostics"].get("r_clip_f_convnext_b", {})
print("train smoke:", train["results"].get("r_clip_f_convnext_b"), d.get("status"), d.get("reason", ""))
if d.get("status") != "ok":
    ok = False
print("SMOKE_OK" if ok else "SMOKE_FAILED")
sys.exit(0 if ok else 1)
