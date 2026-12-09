# Train/Test Evaluation Design Notes

> **Superseded (iteration 11).** This document describes the pre-hardening
> interface: method-run APGD, self-reported `acc_dets` correctness arrays,
> retention metric, 391-example `test_no_imagenet` half. The current
> evaluator, hidden test and scores are described in `HARDENING.md`,
> `briefing/evaluation.md` and `PROGRESS.md`. Kept for history.

Checked:

- `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` point to the matching `eval/train/` and `eval/test/` folders and write `scoring/scores_train.json` / `scoring/scores_test.json`.
- The shell wrappers do not hardcode a single method name; method entries are discovered from artifact files by the Python evaluators.
- `eval/train/` and `eval/test/` do not cross-import from each other or from `method/`.
- No `scoring/scores_train.json` or `scoring/scores_test.json` stub is present.
- Existing metrics are scientific quantities, not paper-agreement or reproduction-error metrics.

Changed:

- Added `description` fields for all active metrics in `scoring/reference.json`.
- Added `clean_to_robust_retention` to both train and test evaluators. This scores how often examples that are clean-correct remain correct under the attack, making it harder to hide a fragile clean-only improvement.
- Added `low_agreement_clean_accuracy` and `low_agreement_linf_robust_accuracy` to both slices. These use NIGHTS metadata to score examples with at most seven annotator votes, adding a harder subpopulation check inside the same artifact-only protocol.
- Kept the train/test split as complementary deterministic halves of the same NIGHTS held-out non-ImageNet artifact, so difficulty stays calibrated while the test examples remain distinct.

Runtime concerns for the next iteration:

- The new low-agreement metrics require `data/downloads/nights/data.csv` to be present and ordered consistently with the method artifact generation. This should hold because the method uses the same NIGHTS CSV loader, but the runner should confirm the metrics execute after `scripts/download.sh`.
- Low-agreement sub-slices are smaller than the full half-slices, so their scores may be noisier. They are weighted lower than the headline clean and robust metrics for that reason.
- The evaluators still require per-example `clean_correct` and APGD `*_correct` arrays. Methods that emit only aggregate counts will fail, which is intentional for slicing but should be watched when future agents add new methods.

Fixed patterns:

- Missing metric descriptions in `reference.json`.
- Weak single-angle aggregate scoring; the split now triangulates clean accuracy, robust accuracy, clean-to-robust retention, and low-agreement behavior.
