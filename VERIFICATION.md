# Verification Report

> **Superseded (iteration 11).** This document describes the pre-hardening
> interface: method-run APGD, self-reported `acc_dets` correctness arrays,
> retention metric, 391-example `test_no_imagenet` half. The current
> evaluator, hidden test and scores are described in `HARDENING.md`,
> `briefing/evaluation.md` and `PROGRESS.md`. Kept for history.

## Initial Assessment

The workspace started this final verification pass at `core_claim_plus`. That
milestone is justified: the repository contains completed NIGHTS 2AFC artifacts,
saved per-example clean and attacked correctness arrays, reusable artifact-only
evaluation scripts, and reproduced scores showing the clean-and-robust gap over
the non-robust baseline.

## Issues Found

None requiring code or scoring changes in this pass.

Previously fixed issues remain resolved: method-agnostic briefing files no
longer name the reproduced model family, the full `scores.json` lower-agreement
metrics are computed from the full artifact, and `scripts/download.sh` has
explicit idempotent guards for every external resource. The only residual
workspace noise is system-managed root state (`README.md`, `manifest.json`, and
deleted `trajectory/*.jsonl` entries), which is outside the research gym
payload and was not modified.

## Fixes Applied

- Removed a generated root `__pycache__/` directory.
- Re-ran `python3 validate.py --compare`; all scoring, separation, train/test,
  and shared-path checks pass.
- Verified download sources with `curl -I -L --max-time 15`: the NIGHTS archive
  returns `200 OK`, and all three Hugging Face model repository pages return
  `200`.
- Spot-checked setup-time GitHub sources for the CLIP and AutoAttack
  dependencies; both resolve successfully.
- Reviewed `briefing/problem.md`, `briefing/evaluation.md`, and
  `scoring/EXPERIMENTS.md` for method leakage; they describe the task and
  scoring without exposing architecture or training details.
- Reviewed `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, and
  `scripts/evaluate_test.sh`; they read saved artifacts, enumerate matching
  methods, write distinct train/test score files, and use disjoint slices.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can use
the problem, data, evaluation, constraints, targets, and direction documents
without seeing the paper's method. Improve-mode agents have the reproduced
method, artifacts, scripts, and documentation. The scoring surface rewards
clean perceptual accuracy, adversarial robustness, robust retention, and
harder lower-agreement examples without optimizing for deviation from the
paper's published values.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the NIGHTS `Linf(4/255)` core slice is packaged;
  secondary NSFW and retrieval claims are not reproduced.
