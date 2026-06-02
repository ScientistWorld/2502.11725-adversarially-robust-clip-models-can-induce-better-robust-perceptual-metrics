#!/usr/bin/env python3
"""Score the held-out test slice for methods present in scores_train.json."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


KNOWN_METHODS = {
    "convnext_base_w": "openclip_convnext_b",
    "convnext_base_w-fare": "r_clip_f_convnext_b",
    "convnext_base_w-tecoa": "r_clip_t_convnext_b",
}


def _accuracy_from_correctness(values: list[object], indices: list[int]) -> float:
    if not values:
        raise ValueError("correctness list is empty")
    correct = [float(values[i]) for i in indices]
    return 100.0 * sum(correct) / len(correct)


def _find_correctness(run: dict, prefix: str) -> list[object]:
    exact_key = f"{prefix}_correct"
    if prefix == "clean":
        exact_key = "clean_correct"
    if exact_key in run:
        return run[exact_key]

    matches = [
        (key, value)
        for key, value in run.items()
        if key.startswith(prefix) and key.endswith("_correct")
    ]
    if not matches:
        raise KeyError(
            f"method artifact has no per-example correctness key for {prefix!r}; "
            "train/test slicing requires *_correct arrays, not aggregate counts"
        )
    if len(matches) > 1:
        matches = sorted(matches, key=lambda item: (_attack_steps(item[0]), item[0]))
    return matches[-1][1]


def _attack_steps(key: str) -> int:
    match = re.search(r"-(\d+)x\d+_", key)
    return int(match.group(1)) if match else -1


def _split_indices(n_examples: int, seed: int) -> list[int]:
    indices = list(range(n_examples))
    random.Random(seed).shuffle(indices)
    return sorted(indices[(n_examples + 1) // 2 :])


def _discover_artifacts(artifacts: list[str] | None) -> list[Path]:
    if artifacts:
        return [Path(path) for path in artifacts]
    return sorted(Path("outputs").glob("*/acc_dets.json"))


def _shortname_from_model_key(model_key: str) -> str:
    for shortname in KNOWN_METHODS:
        if model_key.endswith(shortname):
            return shortname
    return model_key


def _method_name(model_key: str, shortname: str | None, explicit_method: str | None) -> str:
    if explicit_method:
        return explicit_method
    resolved_shortname = shortname or _shortname_from_model_key(model_key)
    return KNOWN_METHODS.get(resolved_shortname, _sanitize_name(resolved_shortname))


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned or "unnamed_method"


def _train_methods(train_scores: Path, experiment: str) -> set[str]:
    if not train_scores.exists():
        raise FileNotFoundError(
            f"{train_scores} is required so the test slice can score the same "
            "method entries as the train slice"
        )
    with train_scores.open() as f:
        scores = json.load(f)
    try:
        results = scores["experiments"][experiment]["results"]
    except KeyError as exc:
        raise KeyError(
            f"train scores do not contain experiment {experiment!r}"
        ) from exc
    return set(results)


def _candidate_entries(
    artifacts: list[Path],
    dataset_key: str,
    shortname: str | None,
    explicit_method: str | None,
) -> dict[str, dict]:
    candidates: dict[str, dict] = {}
    for artifact in artifacts:
        if not artifact.exists():
            raise FileNotFoundError(f"artifact not found: {artifact}")
        with artifact.open() as f:
            raw = json.load(f)
        for model_key, datasets in raw.items():
            if shortname and not model_key.endswith(shortname):
                continue
            if dataset_key not in datasets:
                continue
            method_name = _method_name(model_key, shortname, explicit_method)
            if method_name in candidates:
                raise ValueError(
                    f"multiple artifact entries resolve to method {method_name!r}; "
                    "pass --artifact/--shortname/--method to disambiguate"
                )
            candidates[method_name] = datasets[dataset_key]
    return candidates


def _score_run(run: dict, robust_prefix: str, split_seed: int) -> dict[str, float]:
    clean = _find_correctness(run, "clean")
    robust = _find_correctness(run, robust_prefix)
    if len(clean) != len(robust):
        raise ValueError(
            f"clean and robust correctness arrays differ in length: "
            f"{len(clean)} vs {len(robust)}"
        )
    indices = _split_indices(len(clean), split_seed)
    return {
        "clean_accuracy": _accuracy_from_correctness(clean, indices),
        "linf_robust_accuracy": _accuracy_from_correctness(robust, indices),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", action="append")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--experiment", default="nights_2afc_zero_shot")
    parser.add_argument("--method")
    parser.add_argument("--shortname")
    parser.add_argument("--dataset-key", default="nights_test_no_imagenet_n_ex=1024")
    parser.add_argument("--robust-prefix", default="apgd-ce-100x1")
    parser.add_argument("--split-seed", type=int, default=250211725)
    args = parser.parse_args()

    required_methods = _train_methods(Path(args.train_scores), args.experiment)
    candidates = _candidate_entries(
        _discover_artifacts(args.artifact),
        args.dataset_key,
        args.shortname,
        args.method,
    )
    missing = sorted(required_methods - set(candidates))
    if missing:
        raise KeyError(
            "test slice could not find artifacts for train-scored methods: "
            + ", ".join(missing)
        )

    scores = {"slice": "test", "experiments": {args.experiment: {"results": {}}}}
    results = scores["experiments"][args.experiment]["results"]
    for method_name in sorted(required_methods):
        results[method_name] = _score_run(
            candidates[method_name], args.robust_prefix, args.split_seed
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
