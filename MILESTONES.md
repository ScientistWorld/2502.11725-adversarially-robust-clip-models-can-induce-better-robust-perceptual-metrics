# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
