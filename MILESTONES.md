# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
