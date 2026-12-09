# Progress

## Current Milestone

`core_claim_plus`

## Iteration 11 (hardening): current state

This section supersedes the older notes below. HARDENING.md has the full
before/after report.

**Interface.** A submission is `outputs/<name>/encoder.py` exposing
`load_encoder(device)`, a differentiable image → embedding map. The evaluator
owns the rest:
- the data;
- preprocessing;
- the 2AFC rule;
- all attacks: APGD-CE with 100 iterations (Linf 4/255, L2 3.0), Square Linf,
  and transfer from FARE, TeCoA and CLIP;
- the validity checks;
- an audit-hook guard on the submitted code.

**Slices.** The hidden test is the full NIGHTS test split (1824 triplets), with
labels only in `eval/test/`. The train slice is NIGHTS val (1720).
`scripts/evaluate_{train,test}.sh` take no arguments and score every directory
in `outputs/`.

**Metrics.**
- Clean accuracy.
- Linf robust accuracy.
- L2 robust accuracy (coefficient 0.5).
- Low-agreement clean and Linf accuracy (0.3 each).

Retention was removed.

**Reference on the hidden test:**

| Method | Clean | Linf | L2 | Paper |
|---|---|---|---|---|
| R-CLIP_F | 90.57 | 74.34 | 66.17 | 90.6 / 74.3 / 66.1 |
| R-CLIP_T | 92.27 | 81.91 | 78.40 | 92.3 / 81.9 / 78.5 |
| OpenCLIP | 87.17 | 0 | 0 | 87.2 / 0 / 0 |

**Variants, Δ vs reference.**
- TeCoA: +18.35.
- FARE+TeCoA ensemble: +12.55.
- MLP head: +2.05 (clean only).
- OpenCLIP: −134.20.

**Shortcuts.**
- All 11 REDTEAM shortcuts are closed.
- Of the 4 new shortcuts, 3 fail.
- The one residual is soft snapping to memorised public test images. It scores
  +32.65 and is forbidden in `scoring/CONSTRAINTS.md`.

**How to run.** `scripts/run.sh` reproduces the reference end to end.
`redteam/hardening/run_all.sh` reruns the hardening study.

## What Works (iterations 1–10, historical)

- Paper analysis is complete for the core claim.
- The authors' official perceptual-metrics repository is present under
  `method/perceptual-metrics/`.
- `scripts/method.sh` runs the paper's zero-shot R-CLIP_F ConvNeXt-B 2AFC
  evaluation path: normalized image embeddings, cosine-similarity candidate
  comparison, and APGD robustness evaluation.
- `scripts/evaluate.sh` converts the saved method artifact into
  `scoring/scores.json` without importing method code.
- NIGHTS and the required ConvNeXt-B checkpoints are present under
  `data/downloads/`.
- Continuation audit verified that `scripts/evaluate.sh` works standalone on a
  saved artifact and that `validate.py --reference-only` passes.
- Job `c24e2077-e4c` regenerated all scored artifacts with per-example
  correctness arrays and `eval/collect_scores.py` computes accuracies from those
  arrays.

## Results

- Reproduced scores for the scaled core run are in `scoring/scores.json`.
- R-CLIP_F ConvNeXt-B on 256 NIGHTS `test_no_imagenet` examples with 20-step
  APGD reached 89.06 clean accuracy and 69.53 `Linf(4/255)` robust accuracy.
- Clean OpenCLIP ConvNeXt-B on the same scaled setting reached 85.16 clean
  accuracy and 0.00 `Linf(4/255)` robust accuracy, reproducing the paper's
  robustness gap direction.
- TeCoA/R-CLIP_T ConvNeXt-B on the same scaled setting reached 90.62 clean
  accuracy and 82.42 `Linf(4/255)` robust accuracy.
- A larger `N_EX=1024` matrix uses all 783 available NIGHTS
  `test_no_imagenet` examples. FARE/R-CLIP_F reached 89.27 clean accuracy and
  69.09 robust accuracy; clean OpenCLIP reached 86.08 clean accuracy and 0.00
  robust accuracy.
- TeCoA/R-CLIP_T on the same larger 783-example split reached 91.44 clean
  accuracy and 79.69 `Linf(4/255)` robust accuracy.
- The 100-step APGD rerun on the same 783-example split produced the scored
  values: FARE/R-CLIP_F 89.27 clean / 69.09 robust, clean OpenCLIP 86.08 clean /
  0.00 robust, and TeCoA/R-CLIP_T 91.44 clean / 79.69 robust.
- `scoring/scores.json` now includes the full metric surface declared in
  `scoring/reference.json`: clean accuracy, Linf robust accuracy,
  clean-to-robust retention, and lower-human-agreement clean/robust accuracy.
- Paper reference for the same method on the full setting: 90.6 clean accuracy
  and 74.3 `Linf(4/255)` robust accuracy on NIGHTS.

## Remaining

- Secondary claims such as NSFW retrieval and Oxford/Paris retrieval are not
  reproduced in this package.
- BAPPS is not included. NIGHTS `L2(eps=3)` robustness was added in iteration
  11.

## Issues

- Continuation audit verified the implementation and scores, then fixed a
  deterministic evaluation issue: when a method artifact contains both 20-step
  and 100-step APGD correctness arrays, the evaluator now selects the requested
  attack prefix passed by the run scripts instead of relying on JSON insertion
  order.
- Final integrity pass fixed the standard artifact evaluator so the main
  `scores.json` reports all benchmark metrics rather than only the two headline
  metrics. `python3 validate.py --compare` passes after regenerating the score
  files.
- Continuation audit found that old saved artifacts only contained aggregate
  accuracies. The method now writes per-example clean and robust correctness
  arrays, and `eval/collect_scores.py` computes accuracies from those arrays.
  Job `c24e2077-e4c` refreshed the scored artifacts with the fixed contract.
- NIGHTS is a large public download, approximately 57 GiB compressed.
- The paper's original public checkpoint links point to project-hosted files;
  this workspace uses verified Hugging Face mirrors for the FARE ConvNeXt-B and
  OpenCLIP ConvNeXt-B checkpoints.
- Job `5af7c600-57c` failed before method execution because the container has
  `python3` but not `python`. The job-facing scripts now call `python3`
  explicitly.
- Job `a669c275-3b4` ran the method successfully but initially failed while
  converting artifacts because metric records are stored as `[accuracy, correct,
  n]` lists. The evaluator now extracts the accuracy field and converts
  fractions to percentage points.
- Job `c1bd335c-426` completed the clean OpenCLIP ConvNeXt-B baseline
  successfully.
- The login shell initially lacked the `hf` CLI used by `scripts/download.sh`;
  the script now supports `hf`, `huggingface-cli`, or the Python
  `huggingface_hub` API.
- Job `8cac0d89-588` completed the TeCoA/R-CLIP_T ConvNeXt-B proposed variant
  successfully.
- Job `8b24d397-488` completed the 1024-requested FARE/R-CLIP_F and OpenCLIP
  passes on all 783 examples in the split. It was cancelled after the TeCoA
  computation had logged final batch totals but before the upstream evaluator
  wrote the TeCoA JSON artifact, so the next job reruns only TeCoA.
- Job `27f37d93-62a` completed the focused TeCoA/R-CLIP_T rerun and updated
  `scores.json` with the larger-split result.

## Deviations from Paper

- Scale: the first submitted run uses `N_EX=256` and `N_ITER=20` APGD iterations
  instead of the full NIGHTS test set and 100 APGD iterations. This preserves the
  paper's computation and threat model while keeping the first validation job
  small. Larger runs can be launched by changing environment variables in
  `scripts/run.sh`.
- Final scored run: `N_EX=1024` on `test_no_imagenet` exhausts the available
  split in this workspace, yielding 783 evaluated examples with the paper's
  100-step APGD attack setting.
- Checkpoint source: the implementation uses verified Hugging Face mirrors of
  the paper's FARE ConvNeXt-B and OpenCLIP ConvNeXt-B models rather than the
  original project-hosted checkpoint links, so downloads are reproducible and
  idempotent.
