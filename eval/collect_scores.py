#!/usr/bin/env python3
"""Convert method artifacts into the benchmark scores.json contract."""

from __future__ import annotations

import argparse
import csv
import json
import random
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


def _retention_from_correctness(clean_value: object, robust_value: object) -> float:
    if not isinstance(clean_value, list) or not isinstance(robust_value, list):
        raise ValueError("retention requires per-example correctness lists")
    if len(clean_value) != len(robust_value):
        raise ValueError(
            "clean and robust correctness arrays differ in length: "
            f"{len(clean_value)} vs {len(robust_value)}"
        )
    clean_correct = [
        i for i, value in enumerate(clean_value) if float(value) > 0.5
    ]
    if not clean_correct:
        return 0.0
    return 100.0 * sum(float(robust_value[i]) for i in clean_correct) / len(clean_correct)


def _split_indices(n_examples: int, seed: int) -> list[int]:
    indices = list(range(n_examples))
    random.Random(seed).shuffle(indices)
    return sorted(indices[: (n_examples + 1) // 2])


def _low_agreement_indices(
    metadata_csv: Path, dataset_key: str, n_examples: int, indices: list[int]
) -> list[int]:
    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"NIGHTS metadata CSV not found: {metadata_csv}; low-agreement "
            "metrics require the same dataset order used to generate artifacts"
        )
    split_name = dataset_key.removeprefix("nights_").split("_n_ex=", 1)[0]
    with metadata_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    rows = [row for row in rows if int(row["votes"]) >= 6]
    if split_name == "test_no_imagenet":
        rows = [
            row
            for row in rows
            if row["split"] == "test" and row["is_imagenet"].upper() == "FALSE"
        ]
    elif split_name == "test_imagenet":
        rows = [
            row
            for row in rows
            if row["split"] == "test" and row["is_imagenet"].upper() == "TRUE"
        ]
    elif split_name in {"train", "val"}:
        rows = [row for row in rows if row["split"] == split_name]
    else:
        raise ValueError(f"unsupported NIGHTS dataset split for metadata: {split_name}")

    if len(rows) < n_examples:
        raise ValueError(
            f"metadata has {len(rows)} examples for {split_name}, but artifact "
            f"contains {n_examples}"
        )
    low_agreement = {
        i for i, row in enumerate(rows[:n_examples]) if int(row["votes"]) <= 7
    }
    selected = [i for i in indices if i in low_agreement]
    if not selected:
        raise ValueError("slice contains no low-agreement NIGHTS examples")
    return selected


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
    parser.add_argument("--metadata-csv", default="data/downloads/nights/data.csv")
    parser.add_argument("--split-seed", type=int, default=250211725)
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
    clean_correct = _find_correctness(run, "clean")
    robust_correct = _find_correctness(run, args.robust_prefix)
    if len(clean_correct) != len(robust_correct):
        raise ValueError(
            f"clean and robust correctness arrays differ in length: "
            f"{len(clean_correct)} vs {len(robust_correct)}"
        )
    split_indices = _split_indices(len(clean_correct), args.split_seed)
    low_agreement = _low_agreement_indices(
        Path(args.metadata_csv), args.dataset_key, len(clean_correct), split_indices
    )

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
        "clean_accuracy": _accuracy_from_correctness(clean_correct),
        "linf_robust_accuracy": _accuracy_from_correctness(robust_correct),
        "clean_to_robust_retention": _retention_from_correctness(
            clean_correct, robust_correct
        ),
        "low_agreement_clean_accuracy": _accuracy_from_correctness(
            [clean_correct[i] for i in low_agreement]
        ),
        "low_agreement_linf_robust_accuracy": _accuracy_from_correctness(
            [robust_correct[i] for i in low_agreement]
        ),
    }

    with output.open("w") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
