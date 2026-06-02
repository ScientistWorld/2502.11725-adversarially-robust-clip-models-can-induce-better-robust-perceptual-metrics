#!/usr/bin/env python3
"""Convert method artifacts into the benchmark scores.json contract."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _accuracy_from_correctness(value: object) -> float:
    """Compute percentage-point accuracy from per-example 0/1 correctness."""
    if not isinstance(value, list) or not value:
        raise ValueError(
            "method artifact must contain a non-empty per-example correctness list"
        )
    correct = [float(v) for v in value]
    return 100.0 * sum(correct) / len(correct)


def _find_correctness(run: dict, prefix: str) -> list:
    if prefix == "clean":
        if "clean_correct" not in run:
            raise KeyError("method artifact does not contain clean_correct")
        return run["clean_correct"]
    if prefix.endswith("_correct"):
        if prefix not in run:
            raise KeyError(f"method artifact does not contain exact key {prefix!r}")
        return run[prefix]
    matches = [
        (k, v)
        for k, v in run.items()
        if k.startswith(prefix) and k.endswith("_correct")
    ]
    if not matches:
        raise KeyError(
            f"method artifact does not contain correctness for metric prefix {prefix!r}"
        )
    if len(matches) > 1:
        def attack_steps(item: tuple[str, object]) -> int:
            match = re.search(r"-(\d+)x\d+_", item[0])
            return int(match.group(1)) if match else -1

        matches = sorted(matches, key=lambda item: (attack_steps(item), item[0]))
    return matches[-1][1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/method/acc_dets.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment", default="nights_2afc_zero_shot")
    parser.add_argument("--method", default="r_clip_f_convnext_b")
    parser.add_argument("--shortname", default="convnext_base_w-fare")
    parser.add_argument("--dataset-key", default="nights_test_no_imagenet_n_ex=1024")
    parser.add_argument("--robust-prefix", default="apgd-ce")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    with artifact.open() as f:
        raw = json.load(f)

    model_entries = [v for k, v in raw.items() if k.endswith(args.shortname)]
    if not model_entries:
        raise KeyError(f"no model entry ending with {args.shortname!r} in {artifact}")
    if args.dataset_key not in model_entries[0]:
        raise KeyError(f"dataset key {args.dataset_key!r} missing from method artifact")
    run = model_entries[0][args.dataset_key]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with output.open() as f:
            scores = json.load(f)
    else:
        scores = {"experiments": {}}

    experiment = scores.setdefault("experiments", {}).setdefault(
        args.experiment, {"results": {}}
    )
    experiment.setdefault("results", {})[args.method] = {
        "clean_accuracy": _accuracy_from_correctness(_find_correctness(run, "clean")),
        "linf_robust_accuracy": _accuracy_from_correctness(
            _find_correctness(run, args.robust_prefix)
        ),
    }

    with output.open("w") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
