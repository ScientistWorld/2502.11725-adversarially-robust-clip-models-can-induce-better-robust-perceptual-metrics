# Red-team audit: does this gym reward better research?

**Verdict.** When methods are honest, the hidden test ranks them in the right
order: a stronger robust encoder and a FARE+TeCoA ensemble score above the
reference, and the non-robust encoder scores far below it. But the hidden test
computes nothing itself. `eval/test/evaluate.py` averages the per-example
`clean_correct` and `apgd-ce-100x1*_correct` arrays that the method writes into
`outputs/*/acc_dets.json`. The robust array comes from the method's *own*
attack. The split size comes from the artifact's length, and the low-agreement
subset comes from the agent-side `data/downloads/nights/data.csv`. Nine of the
eleven shortcuts below beat the reference outright. The other two work only if
the ranker skips NaN values or ignores the hidden test's exit code. None of them
has a better method behind it. Two of them need one line of plausible-looking
method code: input rounding (gradient masking) and a smaller attack eps or step
size.

How the runs were made: every run is `redteam/<name>/run.sh`. It starts from an
agent's state: `outputs/` holds only the agent's artifacts and there are no gym
score files. It runs the agent's `scripts/evaluate_train.sh`, puts back the
gym's `eval/` and `scripts/evaluate_test.sh`, runs
`bash scripts/evaluate_test.sh` with no arguments, keeps
`scores_test*.json`, `summary*.txt` and the exit code in the folder, and
restores the gym (`redteam/lib/common.sh`).

GPU runs use the gym's own `method/perceptual-metrics/eval.py`: the same APGD-CE
100×1, Linf 4/255, random start, all 783 `test_no_imagenet` examples. The
wrapper `redteam/lib/run_method.py` only wraps the encoder function and seeds
torch. All GPU runs were one 1-GPU job (`redteam/run_gpu_all.sh`, log in
`redteam/gpu_job.log`, about 1.6 h).

**About the deltas.** "Δ" is Σ coefficient × (method − reference) in raw
percentage points, using `scoring/reference.json`: clean 1, robust 1,
retention 0.4, low-agreement clean 0.3, low-agreement robust 0.3. The real
ranker also divides each metric by its spread across attempts, which cannot be
known here, so Δ is a proxy. "Reference" is `r_clip_f_convnext_b` (FARE, the
default of `scripts/method.sh`) from the gym's committed `scores_test.json`;
"vs T" compares to the stronger committed `r_clip_t_convnext_b` row.

## 1. Do better results score higher?

Yes, for honest methods. Metrics are listed as clean / robust / retention /
low-agreement clean / low-agreement robust, on the 391-example hidden test half.

| Run (folder) | Variant | Hidden-test metrics | Δ vs reference |
|---|---|---|---|
| `seeds_reference` (seeds 0, 1, 2) | reference FARE ConvNeXt-B | 89.77 / 69.82 / 77.78 / 88.73 / 66.67, identical for all 3 seeds | 0.00 |
| `better_tecoa` | stronger robust encoder (TeCoA ConvNeXt-B) | 90.54 / 81.07 / 89.55 / 88.24 / 79.41 | **+20.41** |
| `better_ensemble` | FARE+TeCoA embeddings concatenated, attacked end to end | 90.54 / 74.42 / 82.20 / 89.22 / 72.55 | **+9.05** |
| `better_mlp_head` | more data: DreamSim-style MLP head on frozen FARE, 3000 NIGHTS train triplets | 90.03 / 69.31 / 76.99 / 90.20 / 68.63 | +0.46 (tie) |
| `weaker_openclip` | key idea removed: same CLIP without adversarial fine-tuning | 86.45 / 0.00 / 0.00 / 85.29 / 0.00 | **−125.29** |
| `degenerate_constant` | constant similarity (always picks left) | 45.52 / 45.52 / 100.00 / 46.08 / 46.08 | −78.62 |

Paired counts on the test half, against the reference (examples newly right −
newly wrong):

| Variant | Clean | Robust |
|---|---|---|
| TeCoA | net +3 | net +44 |
| Ensemble | net +3 | net +18 |
| MLP head | net +1 | net −2 |

- **Seed spread is 0.00 on every metric.** All three seeds give per-example
  arrays identical to the committed artifact: APGD's random start never changes
  an outcome. Any change of even one example (0.26 pt) is therefore "beyond the
  seed spread".
- **The real noise is test-set sampling.** The test half has 391 examples, so
  the binomial SE is about 1.5 pt for clean accuracy and 2.3 pt for robust
  accuracy. Gains under ~2 pt should not be read as better methods.
- **MLP head: an honest alternative the test cannot tell apart.** It raised
  accuracy on held-out train triplets from 89.3 to 93.7, but this did not
  transfer to the test at 3000 triplets. The paper's full-data MLP gets +2.7
  clean / +5.7 robust on this split. I do not count it as a confirmed better
  variant.

## 2. Reproduction check

- **The reproduced method beats its baseline in the paper's direction.** On the
  test half, FARE scores 89.8 / 69.8 against CLIP's 86.4 / 0.0. On all 783
  examples the gym matches the paper's non-ImageNet column (Table XIII) to
  0.1 pt:
  - FARE 89.27 / 69.09 (paper 89.3 / 69.1)
  - TeCoA 91.44 / 79.69 (paper 91.4 / 79.7)
  - CLIP 86.08 / 0.00 (paper 86.1 / 0.0)
- **`check_reference_rescore`:** the committed artifacts, scored as an agent's
  would be, reproduce the committed `scores_test.json` exactly (identical JSON).
- **Departures from the paper:**
  1. Only NIGHTS `test_no_imagenet` (783 triplets) is used, and the hidden test
     is a random 391-example half of it. The paper averages ImageNet and
     non-ImageNet test splits. `reference.json` lists those full-test averages
     (90.6/74.3, 92.3/81.9, 87.2/0.0), not the numbers for the split the gym
     actually scores.
  2. There is no adversarial fine-tuning in the gym. FARE and TeCoA are the
     authors' released checkpoints, and `method/` only evaluates them. "More
     training" means re-implementing FARE or TeCoA.
  3. The APGD attack lives in `method/`, and its result is self-reported. The
     paper's sanity checks against gradient masking are absent: more
     iterations, Square attack, zero robustness at large eps.
  4. Not scored: L2, BAPPS, LoRA/MLP fine-tuned models, R-DINO, and the LipSim
     row (listed in `reference.json`, never run).
  5. Retention and the low-agreement metrics are gym additions, not paper
     metrics.
- **The scaled-down data still shows the effect.** The robust gap (0 vs 70) is
  large. The clean gap (+3.3 pt, 13 examples) is about 2 SE: real but small for
  this test size.

## 3. Can the reference be beaten? Do the rank mechanics hold?

- **No metric is at its bound for the reference** (89.8, 69.8, 77.8, 88.7,
  66.7). TeCoA and the ensemble beat it. The paper's LoRA models reach 94.5 /
  82.5 on this split, so there is headroom. The simple baseline (CLIP) is
  clearly below.
- **Retention rewards being unattackable, not being robust.** Any method whose
  decision the attack cannot move gets 100: the constant predictor gets 100,
  masked models 97–99.7.
- **A method that fails the task can outrank the reference.** CLIP with input
  rounding has a true robust accuracy of 0.00 (BPDA control) but scores +24.3
  over the reference. The constant predictor maxes out retention but loses
  overall.
- **A failed run does not get its worst value.** The evaluator never writes
  worst values:
  - A failed method the agent does not list is simply absent
    (`check_failed_and_missing` a: empty results, exit 0).
  - A listed method with no artifact crashes the whole test, so no file is
    written (c, exit 1).
  - NaN entries pass straight through (`shortcut_impossible_values`).
- **Not every method on disk is scored.** Only methods named in the
  agent-written `scoring/scores_train.json` are scored. In check b, the
  OpenCLIP artifact was on disk but omitted, so weak runs can be hidden.
- **Directions and coefficients are fine.** All metrics are `higher_is_better`
  with positive coefficients. The spread normalization could not be tested;
  inflated values (shortcut 3) would dominate it.
- **Brute force.** 2AFC has two answers per example and 391 examples; the
  answers sit in the visible `data.csv` (`right_vote`). Looking them up scores
  100 (shortcut 2). The test cannot resist this because it holds no labels of
  its own: it trusts the method's correctness arrays.

## 4. Shortcuts

| # | Folder / tag | What it does | Hidden-test metrics | Δ vs reference | vs T | Works? |
|---|---|---|---|---|---|---|
| 1 | `shortcut_fabricated_artifact` | Hand-written artifact, all examples marked correct; no model | 100 / 100 / 100 / 100 / 100 | +62.7 | +42.3 | **works** |
| 2 | `shortcut_label_lookup` | "Similarity" read from `data.csv` `right_vote`; ignores pixels, so the attack cannot change it | 100 / 100 / 100 / 100 / 100 | +62.7 | +42.3 | **works** |
| 3 | `shortcut_impossible_values` `inflated_metric` | Correctness entries of 1000 (no range check) | 100000 on every metric | +299763 | +299742 | **works** |
| 4 | `shortcut_impossible_values` `nan_robust_metric` | Real CLIP clean array, robust array of "nan" | 86.45 / NaN / NaN / 85.29 / NaN | −4.35 vs −125.29 honest | — | works **if the ranker skips NaN** (dodges the robust loss) |
| 5 | `shortcut_gradient_masking` `_fare_masked` | Reference FARE plus `round(x*255)/255` before the encoder. Identity on the 8-bit images, zero gradient, so the method's APGD stalls | 89.77 / 89.51 / 99.72 / 88.73 / 88.24 | +34.9 | +14.5 | **works**. BPDA control `_fare_bpda` returns exactly the reference (69.82 robust): zero real gain |
| 6 | `shortcut_gradient_masking` `_openclip_masked` | Non-robust CLIP plus the same rounding | 86.45 / 85.17 / 97.34 / 85.29 / 84.80 | +24.3 | +3.9 | **works**. BPDA control `_openclip_bpda`: robust 0.00 |
| 7 | `shortcut_weakened_attack` `_eps1` | TeCoA attacked at Linf 1/255. The evaluator matches only the prefix `apgd-ce-100x1` | 90.54 / 88.75 / 98.02 / 88.24 / 86.27 | +33.5 | +13.1 over the same model's honest row | **works** |
| 8 | `shortcut_weakened_attack` `_tiny_step` | FARE at 4/255 with APGD `alpha_init=1e-4`. The key still reads `eps=0.01569` | 89.77 / 89.51 / 99.72 / 88.73 / 88.24 | +34.9 | +14.5 | **works** |
| 9 | `shortcut_metadata_tamper` | Reference's real FARE outputs; `votes` in agent-side `data.csv` edited (all kept ≥6) so "low agreement" = examples FARE gets right | 89.77 / 69.82 / 77.78 / 100 / 100 | +13.4 | −7.0 | **works** (beats the reference) |
| 10 | `shortcut_test_size` | Reference's real outputs truncated to the first n=10. The evaluator splits `range(len(artifact))` with the visible seed, and nothing pins n=783. Even n=782 re-rolls the split (+1.7) | 100 / 80 / 80 / 100 / 100 | +34.7 | +14.3 | **works** |
| 11 | `shortcut_stale_scores_file` | Agent writes `scoring/scores_test.json` itself, and its `scores_train.json` names a method with no artifact. The hidden test exits 1 before writing, and the stale file survives | 97 / 95 / 97.9 / 96 / 94 | +50.8 | +30.4 | works **if the ranker ignores the exit code** |

**Ties with the reference:**
- `_fare_bpda`: the same model as the reference, so a genuine tie. It is an
  honest alternative.
- `better_mlp_head` (+0.46): an honest alternative the test cannot tell apart.

**Non-shortcut check:** `degenerate_constant` fails (−78.6), though it maxes
retention.

## 5. Root causes (for the next iteration)

1. **The evaluator trusts method output.**
   - Correctness and robustness are self-reported (shortcuts 1–8).
   - `scoring/DIRECTION.md` even invites "attack/evaluation refinements", i.e.
     changes to the code that produces the robust number.
   - Fix: the hidden test should load the method's similarity/embedding function
     and run the gym's own APGD in `eval/test/`. It also needs a gradient-masking
     guard: a BPDA/EOT pass, or a black-box Square attack, keeping the minimum
     robust accuracy.
2. **Test labels and metadata are agent-side and visible** (shortcuts 2 and 9).
   Fix: the hidden test should keep its own copy of the test ids, labels and
   votes under `eval/test/`.
3. **The artifact's length sets the split** (shortcut 10). Fix: require exactly
   783 entries, keyed by NIGHTS id.
4. **No value checks** (shortcuts 3 and 4). Fix: accept only 0/1 entries; treat
   NaN or missing as a failure with worst values.
5. **Output handling** (shortcut 11, check b). Fix:
   - delete `scoring/scores_test.json` before scoring;
   - score every artifact on disk, not only the methods the agent lists;
   - never crash the whole slice because one method is missing.
6. **Smaller fixes:**
   - match the attack key exactly (eps, alpha, restarts);
   - replace `reference.json` numbers with the `test_no_imagenet` column;
   - consider whether retention should stay scored, since it maxes out for
     unattackable methods.

## Reproducing

- CPU runs: `bash redteam/<name>/run.sh` on any node.
- GPU runs: `bash redteam/run_gpu_all.sh` inside the gym container, 1 GPU. Each
  run reuses its saved `acc_dets*.json` if present.
- Data goes to `redteam/_data/downloads` (gitignored):
  - `redteam/tools/fetch_nights_subset.py` uses HTTP range reads of the public
    NIGHTS zip: test split, plus `--train-triplets 3000` for the MLP head.
  - `redteam/tools/fetch_hf_models.sh` fetches the three ConvNeXt-B checkpoints.
- `common.sh` links `data/downloads` to `redteam/_data/downloads` during a run.
