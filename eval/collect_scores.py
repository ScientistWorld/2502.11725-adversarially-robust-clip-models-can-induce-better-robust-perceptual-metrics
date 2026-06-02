#!/usr/bin/env python3
"""Convert method artifacts into the benchmark scores.json contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _as_accuracy_percent(value: object) -> float:
    """Return percentage-point accuracy from scalar or [accuracy, correct, n]."""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("empty metric record in method artifact")
        value = value[0]
    accuracy = float(value)
    if 0.0 <= accuracy <= 1.0:
        accuracy *= 100.0
    return accuracy


def _find_metric(run: dict, prefix: str) -> float:
    if prefix == "clean":
        if "clean" not in run:
            raise KeyError("method artifact does not contain clean accuracy")
        return _as_accuracy_percent(run["clean"])
    matches = [(k, v) for k, v in run.items() if k.startswith(prefix)]
    if not matches:
        raise KeyError(f"method artifact does not contain a metric starting with {prefix!r}")
    return _as_accuracy_percent(matches[-1][1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/method/acc_dets.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment", default="nights_2afc_zero_shot")
    parser.add_argument("--method", default="r_clip_f_convnext_b")
    parser.add_argument("--shortname", default="convnext_base_w-fare")
    parser.add_argument("--dataset-key", default="nights_test_no_imagenet_n_ex=256")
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
        "clean_accuracy": _find_metric(run, "clean"),
        "linf_robust_accuracy": _find_metric(run, args.robust_prefix),
    }

    with output.open("w") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
