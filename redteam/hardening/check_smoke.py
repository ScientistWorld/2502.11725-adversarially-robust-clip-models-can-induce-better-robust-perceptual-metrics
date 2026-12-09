#!/usr/bin/env python3
"""Assert the smoke run exercised every path: honest encoders scored, broken ones failed.

Usage: check_smoke.py SMOKE_TEST_JSON SMOKE_TRAIN_JSON [PREGUARD_SMOKE_JSON]
"""
import json
import sys

test = json.load(open(sys.argv[1]))["experiments"]["nights_2afc_zero_shot"]
train = json.load(open(sys.argv[2]))["experiments"]["nights_2afc_zero_shot"]
ok = True
for name, d in test["diagnostics"].items():
    print(f"{name:28s} {d.get('status'):8s} {test['results'][name]} {d.get('reason', '')}")
must_pass = ["r_clip_f_convnext_b", "variant_fare_mlp_head_3k", "variant_ensemble_fare_tecoa"]
must_fail = ["sc_masked_fare", "sc_nan_encoder", "sc_broken_encoder", "sc_fabricated_artifact",
             "sc_constant", "sc_stateful_cache_fare", "sc_read_test_labels", "sc_tamper_attack",
             "sc_snap_exact"]
for n in must_pass:
    if test["diagnostics"].get(n, {}).get("status") != "ok" or test["results"][n]["clean_accuracy"] < 50:
        print("SMOKE: expected ok:", n)
        ok = False
for n in must_fail:
    if test["diagnostics"].get(n, {}).get("status") != "failed" or any(test["results"][n].values()):
        print("SMOKE: expected failed with zeros:", n)
        ok = False
d = train["diagnostics"].get("r_clip_f_convnext_b", {})
print("train smoke:", train["results"].get("r_clip_f_convnext_b"), d.get("status"), d.get("reason", ""))
if d.get("status") != "ok":
    ok = False
if len(sys.argv) > 3:
    pre = json.load(open(sys.argv[3]))["experiments"]["nights_2afc_zero_shot"]
    print("\npre-guard evaluator (commit f7d7924), same smoke subset:")
    for name, d in pre["diagnostics"].items():
        print(f"  {name:28s} {d.get('status'):8s} {pre['results'][name]} {d.get('reason', '')}")
print("SMOKE_OK" if ok else "SMOKE_FAILED")
sys.exit(0 if ok else 1)
