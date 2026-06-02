# Evaluation Protocol

Primary benchmark: `nights_2afc_zero_shot`.

Metrics:

- `clean_accuracy`: percent of NIGHTS 2AFC examples where the predicted
  candidate matches the human label.
- `linf_robust_accuracy`: percent of examples still classified correctly after
  an `Linf` adversarial perturbation of the reference image with epsilon `4/255`.
- `clean_to_robust_retention`: percent of clean-correct examples that remain
  correct after the same adversarial perturbation.
- `low_agreement_clean_accuracy`: clean accuracy on examples where annotators
  had lower agreement, defined by at most seven votes for the majority label.
- `low_agreement_linf_robust_accuracy`: robust accuracy on that lower-agreement
  subset.

The paper reports NIGHTS accuracies in percent. This workspace keeps that scale
for both `reference.json` and `scores.json`. The reference table includes a
standard non-robust baseline, a prior robust perceptual metric, and two proposed
methods from the paper for context.

The final scored experiment evaluates the NIGHTS `test_no_imagenet` split with
`N_EX=1024`, which exhausts the 783 examples available after the paper's
filtering in this workspace, and uses 100 APGD cross-entropy attack iterations.
This reproduces the paper's NIGHTS `Linf(4/255)` slice. The paper also reports
additional `L2` and BAPPS evaluations that are not part of this packaged score.

Reusable evaluator:

```bash
bash scripts/evaluate.sh --artifact path/to/acc_dets.json --method method_name
```

The evaluator only reads saved artifacts and writes `scoring/scores.json`.
Future methods can use any implementation strategy as long as they emit the same
artifact structure or provide compatible evaluator arguments.
