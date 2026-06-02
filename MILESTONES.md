# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- The reusable environment implements the paper's actual zero-shot perceptual
  metric computation, includes an independent evaluator, and reproduces the
  core clean-and-robust claim plus a second robust training variant on the
  available NIGHTS split. Remaining gap to fuller reproduction is attack scale:
  20-step APGD was used instead of the paper's 100-step APGD to fit the budget.
