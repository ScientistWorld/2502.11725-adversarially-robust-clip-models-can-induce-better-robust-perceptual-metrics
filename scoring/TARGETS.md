# Scoring Targets

## nights_2afc_zero_shot

Optimize NIGHTS 2AFC perceptual similarity accuracy while preserving robustness
to bounded reference-image perturbations.

Targets:

- Improve `clean_accuracy` on the NIGHTS 2AFC split.
- Improve `linf_robust_accuracy` under the `Linf(4/255)` APGD attack.

Both metrics are required for the core claim. A method that only improves clean
accuracy while collapsing under attack, or only improves robust accuracy by
sacrificing clean alignment, does not satisfy the paper's main claim.
