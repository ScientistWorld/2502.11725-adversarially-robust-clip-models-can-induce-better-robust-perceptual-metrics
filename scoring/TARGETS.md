# Scoring Targets

## nights_2afc_zero_shot

Optimize NIGHTS 2AFC perceptual similarity accuracy while preserving robustness
to bounded reference-image perturbations.

Targets:

- Improve `clean_accuracy` on the NIGHTS 2AFC split.
- Improve `linf_robust_accuracy` under the `Linf(4/255)` APGD attack.
- Improve `clean_to_robust_retention`, so gains in clean accuracy do not come
  from examples that immediately fail under attack.
- Improve the lower-human-agreement subset metrics
  `low_agreement_clean_accuracy` and `low_agreement_linf_robust_accuracy`, which
  check that progress is not limited to the easiest examples.

The clean and robust metrics are required for the core claim. A method that only
improves clean accuracy while collapsing under attack, or only improves robust
accuracy by sacrificing clean alignment, does not satisfy the paper's main
claim.
