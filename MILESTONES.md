# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
