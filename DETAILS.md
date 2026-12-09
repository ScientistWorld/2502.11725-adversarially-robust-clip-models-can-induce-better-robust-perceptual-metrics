# Overview

The paper shows that adversarially robust CLIP vision encoders make better
perceptual similarity metrics. On NIGHTS 2AFC, robust CLIP ConvNeXt-B encoders
match human similarity judgments more often than the clean CLIP model. They
also stay accurate when the reference image is adversarially perturbed, while
the clean CLIP metric is almost completely broken by such perturbations.

The gym measures both sides of that claim on the paper's full NIGHTS test set.
The evaluator runs all the attacks itself, against the submitted encoder. A
method has to improve human alignment without giving up robustness, and
improve robustness without giving up alignment.

---

# Problem Definition

The task is two-alternative forced-choice (2AFC) perceptual similarity on
NIGHTS. Each example has a reference image, two candidate images, and a human
majority vote saying which candidate looks more like the reference.

You submit an image encoder. The evaluator turns it into a perceptual metric:
it embeds each image, normalizes the embedding, and predicts the candidate whose
cosine similarity to the reference is higher. Success is the fraction of
held-out triplets where that prediction matches the human majority.

The benchmark also measures how robust this decision is to adversarial input.
The evaluator perturbs the reference image inside a small, bounded image-space
threat model and checks whether the decision stays correct. There are two
threat models: `Linf` with radius `4/255` (the main one) and `L2` with radius
`3.0`. The evaluator runs every attack itself, against your encoder, using its
input gradients and black-box queries.

What you can change: the encoder, meaning any function from a batch of
224x224 RGB images in `[0, 1]` to embedding vectors. It may be built from
public pretrained models, fine-tuned on NIGHTS train/val or any other data you
are allowed to use, or ensembled. What you cannot change: the decision rule,
the data, the attacks, and the scoring.

---

# Paper Method

The paper builds perceptual metrics from adversarially robust vision encoders.
An image encoder `phi` maps each image to an embedding, which is normalized to
unit length. The perceptual similarity of two images is the cosine similarity
of their normalized embeddings. For NIGHTS 2AFC, the predicted human choice is
the candidate with the higher similarity to the reference.

The reproduced model is the zero-shot `R-CLIP_F ConvNeXt-B`. It is a CLIP
ConvNeXt-B vision encoder (`convnext_base_w`, LAION-2B) adversarially
fine-tuned with FARE. FARE trains the encoder so that the embedding of an
`Linf(4/255)`-perturbed image stays close to the original CLIP model's
embedding of the clean image. This keeps CLIP's representation while making it
robust. No NIGHTS data is used. The package also scores two other models:

- `R-CLIP_T ConvNeXt-B`, which was adversarially fine-tuned with TeCoA (a
  supervised loss on ImageNet text-prompt classification);
- the clean OpenCLIP ConvNeXt-B, which is the non-robust baseline.

All three use the public Hugging Face checkpoints released with the paper.

Implementation:

- `method/encoders.py` loads the checkpoints through the authors' model loader
  (`method/perceptual-metrics/`) and wraps the CLIP vision tower with CLIP
  normalization. Inputs are 224x224 images in `[0, 1]`, as in the paper's
  NIGHTS evaluation of `convnext_base_w`.
- `method/write_submission.py` writes `outputs/<name>/encoder.py` for one model
  or for an ensemble of models (normalized embeddings, concatenated).
- `scripts/method.sh [fare|tecoa]` and `scripts/baseline.sh` write the
  submissions. `scripts/reproduce.sh` writes all three and scores them on the
  train slice.

The paper's APGD robustness evaluation is part of the gym evaluator, not part
of the method. The evaluator applies the same attack to every submitted
encoder.

---

# Evaluation Protocol

Benchmark: `nights_2afc_zero_shot`.

## Submission interface

A method is a directory `outputs/<name>/` that contains `encoder.py`, which
defines

```python
def load_encoder(device: str):
    """Return a callable (normally a torch.nn.Module) mapping a float tensor
    [B, 3, 224, 224] with values in [0, 1] to embeddings [B, D]."""
```

The evaluator owns preprocessing. Each image is resized to 256 on its short
side (bicubic), center-cropped to 224 and scaled to `[0, 1]`. Your encoder
does its own normalization, for example CLIP mean/std. The encoder must:

- be **differentiable** with respect to its input: the white-box attacks use
  input gradients;
- be **deterministic and stateless**: the same image must get the same
  embedding regardless of call order, batch composition or process;
- return finite values, with an embedding dimension of at most 65536;
- compute its output from the input it is given. Perturbed inputs must get
  different embeddings, not stored ones.

Everything else in the directory (weights, helper code) is up to you. The
encoder runs in a fresh process for each evaluation phase, with no network
access. While it runs it may not:
- read the evaluator's files, its prepared inputs or the NIGHTS image folder;
- write where the evaluator reads back;
- start other programs;
- change the evaluator's attack code.

Keep everything the encoder needs inside `outputs/<name>/`, `method/` or the
model downloads.

## What the evaluator does

For every test triplet, the evaluator:

1. embeds both candidates and the clean reference, then predicts the candidate
   with the higher cosine similarity;
2. attacks the reference image, trying to flip your clean decision:
   - `Linf(4/255)`: white-box APGD on the cross-entropy over the two cosine
     similarities (100 iterations, as in the paper); a black-box Square attack;
     transfer attacks crafted on three fixed public CLIP encoders;
   - `L2(3.0)`: white-box APGD (100 iterations);
3. re-embeds every clean and adversarial point in new processes, in shuffled
   order and with different batching, and takes the final decisions from those
   re-embeddings.

Labels are read only after all of your code has exited. The score is computed
from the embeddings alone, so anything else your code writes is ignored.

## Metrics (percent, higher is better)

| metric | coefficient | meaning |
|---|---|---|
| `clean_accuracy` | 1.0 | prediction on clean images matches the human majority |
| `linf_robust_accuracy` | 1.0 | correct on the clean input **and** under every `Linf(4/255)` attack |
| `l2_robust_accuracy` | 0.5 | correct on the clean input **and** under the `L2(3.0)` attack |
| `low_agreement_clean_accuracy` | 0.3 | clean accuracy on triplets with 6 or 7 agreeing votes |
| `low_agreement_linf_robust_accuracy` | 0.3 | `Linf` robust accuracy on that subset |

## Failed runs

A run fails, and gets 0 on every metric, if any of these happen:

- the encoder fails to load, crashes, or returns malformed or non-finite
  embeddings;
- the input gradient is zero or non-finite for more than 1% of examples, as
  happens with non-differentiable preprocessing or a constant output;
- two fresh evaluations of the same points disagree on the decision margin
  (by more than 0.01) for more than 2% of points, as happens with stateful,
  caching or randomized encoders;
- more than 5% of the attacked reference images get an embedding identical to
  the clean one (relative change below 1e-6), as happens when the encoder
  returns stored embeddings;
- the submitted code touches the evaluator in any of the ways listed above;
- any metric comes out impossible.

The test has no time limit. The attacks are fixed, so cost depends only on the
encoder.

## Running it

```bash
bash scripts/evaluate.sh                 # train slice (NIGHTS val, 1720 triplets) -> scoring/scores.json
bash scripts/evaluate.sh --method NAME   # score only outputs/NAME
bash scripts/evaluate.sh --limit 128     # quick development run on a prefix
bash scripts/evaluate.sh --smoke         # 16 triplets, very short attacks
```

The train evaluator scores every directory in `outputs/` (or only those named
with `--method`). It uses the same protocol on the NIGHTS val split, whose
labels are visible to you. The hidden test uses the NIGHTS test split: 1824
triplets with at least 6 agreeing votes, the paper's full NIGHTS test set.
Test images and labels must not be used for development or training.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1.1h | **GPU**: 7.2h
- **Jobs**: 14 total (8 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-09] - core_claim_plus
- Hardening iteration (see HARDENING.md). The evaluator now runs the paper's
  attacks itself against a submitted encoder, on the paper's full NIGHTS test
  set (1824 triplets). The labels are held only in `eval/test/`.
- **Reference R-CLIP_F ConvNeXt-B:** 90.57 clean / 74.34 Linf(4/255) / 66.17
  L2(3.0), against the paper's 90.6 / 74.3 / 66.1.
- **R-CLIP_T:** 92.27 / 81.91 / 78.40 (paper 92.3 / 81.9 / 78.5).
- **OpenCLIP:** 87.17 / 0 / 0 (paper 87.2 / 0 / 0).
- The paper's direction holds: robust CLIP keeps 74% Linf robust accuracy
  where clean CLIP has 0, and is +3.4 better clean (paired p = 5.7e-6).
- All REDTEAM shortcuts are closed. The one residual (memorised public test
  images) is documented.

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
