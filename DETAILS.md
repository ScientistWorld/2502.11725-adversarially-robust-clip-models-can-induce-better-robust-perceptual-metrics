# Overview

> **Superseded (iteration 11).** This document describes the pre-hardening
> interface: method-run APGD, self-reported `acc_dets` correctness arrays,
> retention metric, 391-example `test_no_imagenet` half. The current
> evaluator, hidden test and scores are described in `HARDENING.md`,
> `briefing/evaluation.md` and `PROGRESS.md`. Kept for history.

This paper shows that adversarially robust CLIP vision encoders can serve as
better perceptual similarity metrics. The core claim is that robust CLIP
ConvNeXt-B encoders improve NIGHTS 2AFC clean accuracy while also retaining high
accuracy under adversarial perturbations, unlike standard CLIP metrics that are
almost completely brittle.

The workspace reproduces the zero-shot NIGHTS 2AFC setting with the paper's
cosine-similarity decision rule and APGD robustness evaluation. The benchmark
tracks both clean accuracy and `Linf(4/255)` robust accuracy so future agents
must improve the clean-and-robust tradeoff rather than only one side.

---

# Problem Definition

The task is two-alternative forced-choice (2AFC) perceptual similarity on
NIGHTS. Each example contains a reference image, two candidate images, and a
binary human-preference label indicating which candidate is more perceptually
similar to the reference.

A submitted method must score each candidate against the reference and predict
the more similar candidate. Success is measured by classification accuracy over
the held-out NIGHTS split.

The benchmark also measures adversarial robustness of this decision rule. The
reference image is perturbed inside a bounded image-space threat model, and the
method is scored on whether its 2AFC decision remains correct after the attack.
The main threat model is `Linf` radius `4/255`, matching the paper's zero-shot
NIGHTS robustness setting.

The reusable output contract is a JSON artifact with per-example clean and
attacked correctness for a named NIGHTS split and sample count. Evaluation code
reads this artifact, computes percentage accuracies, and writes
`scoring/scores.json`; it does not import or rerun any method code.

---

# Paper Method

The paper induces perceptual metrics from adversarially robust vision encoders.
For an image encoder `phi`, each image is mapped to an embedding and normalized
to unit norm. The perceptual similarity between two images is the cosine
similarity of their normalized embeddings.

For NIGHTS 2AFC, the method computes:

1. the normalized embedding of the reference image,
2. the normalized embeddings of both candidate images,
3. cosine similarity between the reference and each candidate,
4. the candidate with larger similarity as the predicted human preference.

The proposed zero-shot model used for the core reproduction is
`R-CLIP_F ConvNeXt-B`: a CLIP ConvNeXt-B vision encoder adversarially
fine-tuned with FARE. FARE adversarially fine-tunes the vision encoder so that
the perturbed-image embedding stays close to the original clean CLIP embedding,
preserving CLIP's representation while making it robust. The package also
scores `R-CLIP_T ConvNeXt-B`, produced by TeCoA supervised adversarial
fine-tuning against ImageNet text-prompt classification.

The workspace uses the paper authors' public evaluation code and public Hugging
Face checkpoints for the FARE, TeCoA, and clean OpenCLIP ConvNeXt-B models.

For adversarial evaluation, the method attacks the 2AFC decision with APGD on a
cross-entropy loss over the two candidate similarities. The attack perturbs the
reference image inside the configured threat model (`Linf`, epsilon `4/255` for
the core run), then evaluates the same cosine-similarity decision rule on the
perturbed reference. The final scored run uses the paper's 100-step APGD setting
on all 783 available NIGHTS `test_no_imagenet` examples in this workspace.

The method implementation lives in `method/perceptual-metrics/`. The wrapper
`scripts/method.sh` runs the zero-shot NIGHTS experiment and calls
`scripts/evaluate.sh` to convert the saved accuracy dictionary into
`scoring/scores.json`.

---

# Evaluation Protocol

Primary benchmark: `nights_2afc_zero_shot`.

Metrics:

- `clean_accuracy`: percent of NIGHTS 2AFC examples where the predicted
  candidate matches the human label.
- `linf_robust_accuracy`: percent of examples still classified correctly after
  an `Linf` adversarial perturbation of the reference image with epsilon `4/255`.
- `clean_to_robust_retention`: percent of clean-correct examples that remain
  correct after the same adversarial perturbation.
- `low_agreement_clean_accuracy`: clean accuracy on examples where annotators
  had lower agreement, defined by at most seven votes for the majority label.
- `low_agreement_linf_robust_accuracy`: robust accuracy on that lower-agreement
  subset.

The paper reports NIGHTS accuracies in percent. This workspace keeps that scale
for both `reference.json` and `scores.json`. The reference table includes a
standard non-robust baseline, a prior robust perceptual metric, and two proposed
methods from the paper for context.

The final scored experiment evaluates the NIGHTS `test_no_imagenet` split with
`N_EX=1024`, which exhausts the 783 examples available after the paper's
filtering in this workspace, and uses 100 APGD cross-entropy attack iterations.
This reproduces the paper's NIGHTS `Linf(4/255)` slice. The paper also reports
additional `L2` and BAPPS evaluations that are not part of this packaged score.

Reusable evaluator:

```bash
bash scripts/evaluate.sh --artifact path/to/acc_dets.json --method method_name
```

The evaluator only reads saved artifacts and writes `scoring/scores.json`.
Future methods can use any implementation strategy as long as they emit the same
artifact structure or provide compatible evaluator arguments.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 44m | **GPU**: 0.3h
- **Jobs**: 6 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 20:50] - none
- Read the paper and identified the core reproducible claim: zero-shot robust
  CLIP ConvNeXt-B improves NIGHTS 2AFC clean accuracy and adversarial robustness.
- Cloned the authors' official repository and wired the FARE ConvNeXt-B model to
  a verified public Hugging Face checkpoint.
- Built method, evaluation, download, and run scripts for an initial NIGHTS
  smoke-test job.

### [2026-06-02 21:25] - none
- Job `5af7c600-57c` failed before running the method because `/usr/bin/python`
  was absent in the compute container.
- Patched job-facing scripts to use `python3` and revalidated the evaluator.

### [2026-06-02 21:40] - method_runs
- Job `a669c275-3b4` ran the paper's R-CLIP_F ConvNeXt-B perceptual metric on
  NIGHTS end-to-end.
- The run produced `outputs/method/acc_dets.json` with clean and adversarial
  2AFC accuracies.

### [2026-06-02 21:45] - core_claim
- Patched `eval/collect_scores.py` to parse the method artifact honestly and
  report percentage-point accuracies matching `reference.json`.
- Reproduced the core clean-and-robust claim on the 256-example scaled setting:
  R-CLIP_F ConvNeXt-B reached 89.06 clean accuracy and 69.53 `Linf(4/255)`
  robust accuracy.
- The clean OpenCLIP ConvNeXt-B baseline on the same scaled setting reached
  85.16 clean accuracy and 0.00 robust accuracy, matching the paper's claim that
  non-robust CLIP collapses under the adversarial reference-image attack.

### [2026-06-02 22:00] - core_claim_plus
- Ran the paper's TeCoA/R-CLIP_T ConvNeXt-B variant on the same scaled NIGHTS
  setting.
- R-CLIP_T ConvNeXt-B reached 90.62 clean accuracy and 82.42 `Linf(4/255)`
  robust accuracy, extending the core claim to a second robust training recipe.

### [2026-06-02 22:20] - core_claim_plus
- Job `8b24d397-488` expanded FARE/R-CLIP_F and OpenCLIP to all 783 available
  examples in the NIGHTS `test_no_imagenet` split, requested as `N_EX=1024`.
- FARE/R-CLIP_F reached 89.27 clean accuracy and 69.09 robust accuracy;
  OpenCLIP reached 86.08 clean accuracy and 0.00 robust accuracy.
- The same job was cancelled after TeCoA/R-CLIP_T computed its final batch but
  before the method artifact was saved, so a focused TeCoA rerun is submitted.

### [2026-06-02 22:35] - core_claim_plus
- Job `27f37d93-62a` completed the TeCoA/R-CLIP_T recovery run on the same 783
  examples.
- TeCoA/R-CLIP_T reached 91.44 clean accuracy and 79.69 `Linf(4/255)` robust
  accuracy, close to the paper's 92.3 clean and 81.9 robust reference.
- `scripts/reproduce.sh` now runs the scored FARE, OpenCLIP, and TeCoA matrix.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.4h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:38] - core_claim_plus
- Completed the 100-step APGD rerun for FARE/R-CLIP_F, TeCoA/R-CLIP_T, and clean OpenCLIP ConvNeXt-B on all 783 available NIGHTS `test_no_imagenet` examples.
- Regenerated method and baseline artifacts with per-example clean and robust correctness arrays, so `eval/collect_scores.py` now computes scores from method outputs rather than copying aggregate accuracies.
- Results remain stable versus the 20-step run: R-CLIP_F 89.27 clean / 69.09 robust, TeCoA/R-CLIP_T 91.44 clean / 79.69 robust, OpenCLIP 86.08 clean / 0.00 robust.

### [2026-06-02 22:30] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Existing 20-step results support the core clean-and-robust claim, but the saved artifacts predate the stricter evaluator that computes scores from per-example correctness arrays.
- Submitted follow-up job will regenerate the FARE/R-CLIP_F, TeCoA/R-CLIP_T, and OpenCLIP matrix with the fixed artifact contract at 100 APGD iterations.

### [2026-06-02 22:07] - core_claim_plus
- Reproduced the paper's NIGHTS zero-shot 2AFC core claim on the full available `test_no_imagenet` split in this workspace.
- Added both the clean OpenCLIP ConvNeXt-B baseline and TeCoA/R-CLIP_T ConvNeXt-B proposed variant, showing the same clean-and-robust ordering as the paper.
- Current scaled APGD setting uses 20 attack iterations; next submitted job reruns the comparable matrix at 100 iterations.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:12] - core_claim_plus
- Final verification found the claimed milestone justified.
- Removed method-specific model names from method-agnostic evaluation briefing.
- Verified download URLs resolve, score files validate, and train/test
  evaluation reads saved artifacts without importing method code.

### [2026-06-02 23:04] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` from
  saved per-example artifacts.
- Fixed `eval/collect_scores.py` so the standard evaluator emits all declared
  metrics, including robust retention and the lower-agreement NIGHTS slice.
- Re-ran `python3 validate.py --compare`; all scoring and separation checks
  pass.

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:12] - core_claim_plus
- Final verification found the claimed milestone justified.
- Removed method-specific model names from method-agnostic evaluation briefing.
- Verified download URLs resolve, score files validate, and train/test
  evaluation reads saved artifacts without importing method code.

### [2026-06-02 23:04] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` from
  saved per-example artifacts.
- Fixed `eval/collect_scores.py` so the standard evaluator emits all declared
  metrics, including robust retention and the lower-agreement NIGHTS slice.
- Re-ran `python3 validate.py --compare`; all scoring and separation checks
  pass.

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 1.6h
- **Jobs**: 9 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:12] - core_claim_plus
- Final verification found the claimed milestone justified.
- Removed method-specific model names from method-agnostic evaluation briefing.
- Verified download URLs resolve, score files validate, and train/test
  evaluation reads saved artifacts without importing method code.

### [2026-06-02 23:04] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` from
  saved per-example artifacts.
- Fixed `eval/collect_scores.py` so the standard evaluator emits all declared
  metrics, including robust retention and the lower-agreement NIGHTS slice.
- Re-ran `python3 validate.py --compare`; all scoring and separation checks
  pass.

### [2026-06-02 22:49] - core_claim_plus
- Continuation audit confirmed that the workspace implements the paper's actual
  robust CLIP perceptual metric pipeline rather than a surrogate.
- Revalidated artifact-only scoring and fixed robust-score selection so the
  requested APGD step count is used deterministically.

### [2026-06-02 12:30] - core_claim_plus
- Reproduced the NIGHTS zero-shot clean-and-robust claim on the available
  `test_no_imagenet` split with 100-step APGD.
- Scored clean OpenCLIP ConvNeXt-B, R-CLIP_F ConvNeXt-B, and R-CLIP_T
  ConvNeXt-B through the reusable evaluator.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
