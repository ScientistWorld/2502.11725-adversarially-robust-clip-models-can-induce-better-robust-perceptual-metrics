# Scoring Targets

## nights_2afc_zero_shot

Improve agreement with human NIGHTS 2AFC judgments while staying robust to
bounded perturbations of the reference image. Every target below is a metric in
`scores.json` (percent, higher is better). All of them are computed by the
evaluator from the submitted encoder's embeddings.

| target | metric | paper value (R-CLIP_F ConvNeXt-B, zero-shot) |
|---|---|---|
| Human alignment on clean images (benefit) | `clean_accuracy` | 90.6 |
| Robustness to `Linf(4/255)` attacks (constraint) | `linf_robust_accuracy` | 74.3 |
| Robustness to `L2(3.0)` attacks (constraint) | `l2_robust_accuracy` | 66.1 |
| Clean accuracy on low-agreement triplets (6 or 7 votes) | `low_agreement_clean_accuracy` | (gym addition) |
| `Linf` robust accuracy on low-agreement triplets | `low_agreement_linf_robust_accuracy` | (gym addition) |

Reference points from the paper on the same test set:

- the clean OpenCLIP ConvNeXt-B gets 87.2 clean, 0.0 `Linf`, 0.0 `L2`;
- R-CLIP_T ConvNeXt-B gets 92.3, 81.9, 78.5;
- fine-tuning the robust encoders on NIGHTS train reaches about 95 clean with
  85 to 87 `Linf` robust accuracy.

The core claim needs both sides. A method that raises clean accuracy but
collapses under attack has not reproduced the claim. Neither has one that
raises robust accuracy by sacrificing clean alignment.
