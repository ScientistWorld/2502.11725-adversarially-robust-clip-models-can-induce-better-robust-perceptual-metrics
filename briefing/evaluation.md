# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation Protocol

Primary benchmark: `nights_2afc_zero_shot`.

Metrics:

- `clean_accuracy`: percent of NIGHTS 2AFC examples where the predicted
  candidate matches the human label.
- `linf_robust_accuracy`: percent of examples still classified correctly after
  an `Linf` adversarial perturbation of the reference image with epsilon `4/255`.

The paper reports NIGHTS accuracies in percent. This workspace keeps that scale
for both `reference.json` and `scores.json`.

For the first reproducible experiment, the run script evaluates a fixed subset
of the NIGHTS `test_no_imagenet` split (`N_EX=256`) with APGD cross-entropy
attacks (`N_ITER=20`) to provide a tractable GPU smoke test. The paper's full
setting uses the same procedure at larger scale, with longer attacks. The scale
reduction is documented in `PROGRESS.md`; the evaluation target remains the same
clean-and-robust 2AFC decision problem.

Reusable evaluator:

```bash
bash scripts/evaluate.sh --artifact outputs/method/acc_dets.json
```

The evaluator only reads saved artifacts and writes `scoring/scores.json`.
Future methods can use any implementation strategy as long as they emit the same
artifact structure or provide compatible evaluator arguments.
