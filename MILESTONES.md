# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 22:07] - core_claim_plus
- Reproduced the paper's NIGHTS zero-shot 2AFC core claim on the full available `test_no_imagenet` split in this workspace.
- Added both the clean OpenCLIP ConvNeXt-B baseline and TeCoA/R-CLIP_T ConvNeXt-B proposed variant, showing the same clean-and-robust ordering as the paper.
- Current scaled APGD setting uses 20 attack iterations; next submitted job reruns the comparable matrix at 100 iterations.

## Stop Justification
- Current package is usable at `core_claim_plus`; additional jobs can reduce the remaining scale deviation.
