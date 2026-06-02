# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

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

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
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

The reusable output contract is a JSON artifact with clean and attacked
accuracies for a named NIGHTS split and sample count. Evaluation code reads this
artifact and writes `scoring/scores.json`; it does not import or rerun any method
code.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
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
fine-tuned with FARE. The workspace uses the paper authors' public evaluation
code and a public Hugging Face FARE ConvNeXt-B checkpoint, with a small patch so
OpenCLIP loads the checkpoint directly from the local/downloaded Hugging Face
cache.

For adversarial evaluation, the method attacks the 2AFC decision with APGD on a
cross-entropy loss over the two candidate similarities. The attack perturbs the
reference image inside the configured threat model (`Linf`, epsilon `4/255` for
the core run), then the same cosine-similarity decision rule is evaluated on the
perturbed reference.

The method implementation lives in `method/perceptual-metrics/`. The wrapper
`scripts/method.sh` runs the zero-shot NIGHTS experiment and calls
`scripts/evaluate.sh` to convert the saved accuracy dictionary into
`scoring/scores.json`.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation Protocol

Primary benchmark: `nights_2afc_zero_shot`.

Metrics:

- `clean_accuracy`: percent of NIGHTS 2AFC examples where the predicted
  candidate matches the human label.
- `linf_robust_accuracy`: percent of examples still classified correctly after
  an `Linf` adversarial perturbation of the reference image with epsilon `4/255`.

The paper reports NIGHTS accuracies in percent. This workspace keeps that scale
for both `reference.json` and `scores.json`.

For the first reproducible experiment, the run script evaluates a fixed subset
of the NIGHTS `test_no_imagenet` split (`N_EX=256`) with APGD cross-entropy
attacks (`N_ITER=20`) to provide a tractable GPU smoke test. The paper's full
setting uses the same procedure at larger scale, with longer attacks. The scale
reduction is documented in `PROGRESS.md`; the evaluation target remains the same
clean-and-robust 2AFC decision problem.

Reusable evaluator:

```bash
bash scripts/evaluate.sh --artifact outputs/method/acc_dets.json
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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
