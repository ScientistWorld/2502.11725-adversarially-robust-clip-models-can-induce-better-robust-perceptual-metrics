# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed NIGHTS 2AFC artifacts,
saved clean and attacked per-example correctness arrays, reusable evaluation
scripts, and prior validation passing. The claimed milestone was justified:
the implementation runs the paper's actual perceptual-similarity pipeline and
the reproduced scores show the clean-and-robust gap over the baseline.

## Issues Found

- Minor: `briefing/evaluation.md`, a method-agnostic file, named specific model
  families from the reproduced method table.
- Minor: `scripts/download.sh` used Hugging Face cache behavior for idempotence
  but did not make the per-repository guard explicit.
- Minor: the full-run `scores.json` lower-agreement metrics were computed on
  the visible train half rather than the full artifact. The train/test score
  files themselves were already sliced correctly.

## Fixes Applied

- Rewrote the evaluation briefing to describe baselines and proposed methods
  generically, and added descriptions for every scored metric.
- Added explicit Hugging Face cache-directory guards to `scripts/download.sh`.
- Updated `eval/collect_scores.py` so full `scores.json` lower-agreement metrics
  use the full scored artifact, then regenerated `scoring/scores.json`.
- Expanded `scoring/TARGETS.md` to include the retention and lower-agreement
  metrics.
- Verified `https://data.csail.mit.edu/nights/nights.zip` returns `200 OK`, and
  verified the three Hugging Face model repository API endpoints return `200`.
- Ran `python3 validate.py --compare`; all scoring and separation checks pass.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can read
the problem and evaluation files without receiving the paper's method, while
improve-mode agents have the reproduced method, artifacts, and documentation.
The evaluator reads saved outputs rather than rerunning method code, and the
scoring surface rewards clean perceptual accuracy, adversarial robustness,
robust retention, and harder lower-agreement examples.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the NIGHTS `Linf(4/255)` core slice is packaged; secondary
  NSFW and retrieval claims are not reproduced.
