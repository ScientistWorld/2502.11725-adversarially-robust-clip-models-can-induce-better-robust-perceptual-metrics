# Constraints

For comparable scores, future agents should hold the following fixed unless they
explicitly create and document a new experiment name:

- Dataset: NIGHTS 2AFC, `test_no_imagenet` for the current core run.
- Decision interface: one reference image, two candidate images, one binary
  prediction.
- Robustness threat model: perturb the reference image only, `Linf` radius
  `4/255`, APGD cross-entropy attack.
- Metric scale: report accuracies as percentages.
- Evaluation separation: `eval/` must read method artifacts and must not import
  `method/`.

Resource scaling is allowed for development runs (`N_EX`, attack iterations, or
batch size), but scores for a new scale should use an explicit artifact key and
be documented in `PROGRESS.md`.

## Compliance Checklist

- [ ] NIGHTS 2AFC examples are used for evaluation.
- [ ] Predictions use one reference image and two candidate images.
- [ ] Robustness evaluation attacks only the reference image.
- [ ] The `Linf(4/255)` perturbation bound is preserved.
- [ ] `eval/` reads artifacts and does not import from `method/`.
