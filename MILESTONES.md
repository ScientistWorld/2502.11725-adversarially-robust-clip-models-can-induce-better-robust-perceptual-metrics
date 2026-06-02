# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 22:30] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Existing 20-step results support the core clean-and-robust claim, but the saved artifacts predate the stricter evaluator that computes scores from per-example correctness arrays.
- Submitted follow-up job will regenerate the FARE/R-CLIP_F, TeCoA/R-CLIP_T, and OpenCLIP matrix with the fixed artifact contract at 100 APGD iterations.

### [2026-06-02 22:07] - core_claim_plus
- Reproduced the paper's NIGHTS zero-shot 2AFC core claim on the full available `test_no_imagenet` split in this workspace.
- Added both the clean OpenCLIP ConvNeXt-B baseline and TeCoA/R-CLIP_T ConvNeXt-B proposed variant, showing the same clean-and-robust ordering as the paper.
- Current scaled APGD setting uses 20 attack iterations; next submitted job reruns the comparable matrix at 100 iterations.

## Stop Justification
- Active continuation is at `core_claim` until the fixed evaluator artifact job completes.
