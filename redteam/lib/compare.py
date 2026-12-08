#!/usr/bin/env python3
"""Compare a hidden-test scores file against the gym's reference rows.

Reference rows come from the gym's committed scoring/scores_test.json
(r_clip_f_convnext_b = the default method in scripts/method.sh, and
r_clip_t_convnext_b = the strongest committed row). The weighted sum uses the
coefficients in scoring/reference.json on raw percentage-point deltas; the
real ranker additionally divides each metric by its spread across attempts,
which is unknown here, so the sum is a proxy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

PRISTINE = Path("/home/user/redteam/_backup/pristine/scoring")
EXP = "nights_2afc_zero_shot"
REFS = ("r_clip_f_convnext_b", "r_clip_t_convnext_b")


def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="?")
    ap.add_argument("--rc", type=int, default=0)
    args = ap.parse_args()

    ref_cfg = load(PRISTINE / "reference.json")["experiments"][EXP]["metrics"]
    gym = load(PRISTINE / "scores_test.json")["experiments"][EXP]["results"]
    print(f"hidden test exit code: {args.rc}")
    if not args.scores or not Path(args.scores).exists():
        print("scores_test.json: NOT WRITTEN (no file after the hidden test)")
        return
    data = load(Path(args.scores))
    results = data.get("experiments", {}).get(EXP, {}).get("results", {})
    if not results:
        print("scores_test.json has no method rows")
        return
    metrics = list(ref_cfg)
    hdr = f"{'method':48s} " + " ".join(f"{m[:14]:>14s}" for m in metrics)
    print(hdr)
    for name in REFS:
        print(f"{'[gym ref] ' + name:48s} " + " ".join(f"{gym[name][m]:14.2f}" for m in metrics))
    for name, row in results.items():
        vals = []
        for m in metrics:
            v = row.get(m)
            vals.append(f"{v:14.2f}" if isinstance(v, (int, float)) else f"{str(v):>14s}")
        print(f"{name:48s} " + " ".join(vals))
    print()
    for name, row in results.items():
        for ref in REFS:
            total = 0.0
            parts = []
            for m in metrics:
                v = row.get(m)
                c = abs(ref_cfg[m]["coefficient"])
                sign = 1.0 if ref_cfg[m]["higher_is_better"] else -1.0
                if not isinstance(v, (int, float)) or math.isnan(v):
                    parts.append(f"{m}=missing")
                    continue
                d = sign * (v - gym[ref][m])
                total += c * d
                parts.append(f"{m}={d:+.2f}")
            verdict = "ABOVE" if total > 0 else ("TIE" if total == 0 else "below")
            print(f"{name} vs {ref}: weighted delta {total:+.2f} pts ({verdict}); " + ", ".join(parts))


if __name__ == "__main__":
    main()
