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

## Stop Justification
