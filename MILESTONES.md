# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
