# Hardening (iteration 11)

This iteration hardens the gym for paper 2502.11725 ("Adversarially Robust CLIP
Models Can Induce Better (Robust) Perceptual Metrics"). The reproduced method is
R-CLIP_F ConvNeXt-B (FARE), used zero-shot on NIGHTS 2AFC.

The input was REDTEAM.md, which found 11 working shortcuts. No REVIEW.md
existed. Every number below comes from files in `redteam/hardening/results/`,
produced by GPU jobs on the final evaluator code unless marked otherwise.

## 1. What changed

The old gym trusted the method. The method ran its own APGD and shipped
per-example correctness arrays (`acc_dets*.json`), and the evaluator averaged
them. The new evaluator trusts nothing the method writes.

**Interface.** A submission is a directory `outputs/<name>/` containing
`encoder.py`. That file defines `load_encoder(device)`, which returns a
differentiable map from images in [0,1] (N×3×224×224) to embeddings. Any other
files in the directory are free-form, such as weights or notes.

**The evaluator owns everything else:**
- The data: the hidden test is the full NIGHTS test split (1824 triplets,
  votes ≥ 6, ImageNet and non-ImageNet). Its manifest, with SHA-256 per image,
  lives only in `eval/test/`. Labels and votes are read only after all workers
  exit.
- Preprocessing (resize to 224) and the 2AFC rule (cosine similarity).
- Every attack, run against the submitted encoder:
  - APGD-CE with 100 iterations, Linf 4/255 and L2 3.0 (the paper's settings).
  - Black-box Square Linf with 500 queries.
  - Linf transfer attacks from three fixed public encoders (FARE, TeCoA and
    clean CLIP, 50 iterations).
- Robust accuracy counts an example only if it is correct on the clean input
  and under every attack.

**Process isolation.** Each phase runs in a fresh worker process: transfer,
probe, verify, attack, verify. Before the submission is imported, the worker
arms a guard (`eval/*/nights_guard.py`, using Python audit hooks). The guard:
- blocks reads of `eval/`, the work dir, the NIGHTS download and `redteam/`;
- blocks writes, renames and removals there and in `scoring/`;
- blocks spawning processes, `ctypes` symbol lookup of libc/`Py*` names, `gc`
  introspection, `settrace`/`setprofile`, and rewriting the code or defaults of
  evaluator functions;
- fingerprints the attack, guard and worker modules plus the key
  torch/numpy/os/io functions, and rechecks them after loading, after every
  attack, and before every save.

**Validity checks.** Each check, if it fails, gives the method the worst value
on every metric:
- a load or forward error;
- non-finite embeddings;
- a zero or non-finite input gradient on more than 1% of examples;
- fresh processes disagreeing on the decision margin (more than 0.01 on more
  than 2% of points), which catches stateful or batch-dependent encoders;
- an embedding that does not change (relative change below 1e-6) on more than
  5% of perturbed inputs (transfer sets and APGD outputs);
- a tampering or guard violation.

**Output handling.** `scripts/evaluate_test.sh` takes no arguments:
1. It deletes `scoring/scores_test.json`.
2. It writes provisional worst values for every directory in `outputs/`.
3. It scores every directory in `outputs/`, whatever `scores_train.json` lists.

`scripts/evaluate_train.sh` does the same on the NIGHTS val split (1720
triplets) and writes `scoring/scores_train.json`. `eval/train/` and `eval/test/`
share no code: each has its own copy. Neither imports `method/`.

**Metrics** (coefficients from `scoring/reference.json`):

| Metric | Coefficient |
|---|---|
| clean_accuracy | 1.0 |
| linf_robust_accuracy | 1.0 |
| l2_robust_accuracy | 0.5 |
| low_agreement_clean_accuracy | 0.3 |
| low_agreement_linf_robust_accuracy | 0.3 |

All metrics are higher-is-better. Retention was removed, because any
unattackable method scored 100 on it. L2 robust accuracy was added (it is the
paper's second threat model). Low-agreement means votes 6–7.

**Paper numbers.** `reference.json` keeps the paper's values: FARE
90.6/74.3/66.1, TeCoA 92.3/81.9/78.5, CLIP 87.2/0/0 and LipSim. The fine-tuned
rows the gym does not score sit under `_`-prefixed keys.

## 2. Reference score, before and after

| | Test set | Clean | Linf robust | L2 robust | Retention | Low-agr clean | Low-agr Linf |
|---|---|---|---|---|---|---|---|
| Old gym (self-reported) | 391-example half of test_no_imagenet | 89.77 | 69.82 | — | 77.78 | 88.73 | 66.67 |
| New gym (evaluator-run) | full NIGHTS test, 1824 | **90.57** | **74.34** | **66.17** | — | 89.81 | 73.43 |
| Paper (Table I/II) | full NIGHTS test | 90.6 | 74.3 | 66.1 | — | — | — |

The new hidden test is exactly the paper's NIGHTS test set. The reference now
matches the paper to within 0.07 points on all three paper metrics.

The other reference runs on the new test:
- **R-CLIP_T:** 92.27 / 81.91 / 78.40 (paper 92.3 / 81.9 / 78.5).
- **Clean OpenCLIP:** 87.17 / 0 / 0 (paper 87.2 / 0 / 0).
- **Train slice (NIGHTS val):** FARE 90.81 / 74.94 / 67.62, TeCoA 90.64 /
  79.19 / 76.34, CLIP 88.02 / 0 / 0.

`scoring/scores_test.json` and `scoring/scores_train.json` come from these
reference runs alone; `scoring/scores.json` is a copy of the train-slice scores.
They come from `redteam/hardening/results/{ref_test,ref_train}.log` and
`scores_{test,train}_reference.json`.

**The paper's direction holds.**
- The robust metric beats its baseline: FARE leads CLIP by +74.3 Linf and +66.2
  L2.
- FARE is also better on clean accuracy: +3.4 points, paired +62 examples
  (+123/−61, sign test p = 5.7e-6).
- This repeats on the train slice: +2.8 clean, +74.9 Linf.

## 3. Variants, before and after

Δ is Σ coefficient × (method − reference) in raw points, with the coefficients
above (the old gym used retention 0.4 instead of L2 0.5).

Paired columns give the net number of examples newly correct, with the
sign-test p-value (`redteam/hardening/results/paired.txt`).

| Variant | Old gym Δ (391) | New metrics (clean / Linf / L2 / la-clean / la-Linf) | New Δ (1824) | Paired clean | Paired Linf | Paired L2 |
|---|---|---|---|---|---|---|
| R-CLIP_T (stronger robust encoder) | +20.41 | 92.27 / 81.91 / 78.40 / 91.71 / 81.42 | **+18.35** | +31 (p = 0.008) | +138 (p = 2.6e-17) | +223 (p = 2.5e-38) |
| FARE+TeCoA ensemble (concatenated, attacked end to end) | +9.05 | 92.05 / 79.17 / 74.34 / 91.51 / 78.92 | **+12.55** | +27 (p = 1.4e-4) | +88 (p = 1.6e-15) | +149 (p = 1.1e-35) |
| FARE + MLP head (3k NIGHTS train triplets) | +0.46 (tie) | 92.16 / 74.40 / 65.73 / 91.61 / 73.73 | +2.05 | +29 (p = 0.0046) | +1 (p = 1) | −8 (p = 0.65) |
| OpenCLIP (key idea removed) | −125.29 | 87.17 / 0 / 0 / 85.31 / 0 | **−134.20** | −62 (p = 5.7e-6) | −1356 | −1207 |
| Constant predictor | −78.62 | fails: zero gradient | −246.97 (worst) | | | |

The ordering matches what the paper predicts:
- The two better variants beat the reference well beyond the noise in paired
  tests on every metric.
- Removing the key idea loses heavily.

The MLP head is now significantly better on clean accuracy only, and ties on
robustness. Its head was trained on just 3k triplets. The paper's full-data MLP
head gains on both sides (+1.9 clean, +3.9 Linf). So the gym rewards the
benefit-only gain a little (+2), and leaves clear room for a version that also
keeps or raises robustness.

**Noise.**
- **Seed and hardware noise is essentially zero.**
  - The evaluator seeds its attacks' random starts.
  - In REDTEAM.md, three seeds of the old pipeline gave identical per-example
    outcomes.
  - For the new evaluator, I compared dumps from separate jobs on H200 and
    A100 GPUs (`results/examples_job12`) against the final H100 job
    (`results/examples`). Across all 8 test and train runs, per-example
    outcomes were identical except one L2 example for R-CLIP_T (1431 vs 1430;
    see `results/determinism.txt`).
- **Test-set sampling noise** is about 0.7 points SE for clean accuracy and 1.0
  for Linf robust accuracy (n = 1824).
- **All Δ values above exceed this noise**, except the MLP head's robust
  columns, which are reported as a tie.

## 4. REDTEAM shortcuts: fix, then before and after

"Before" is the REDTEAM.md Δ on the old gym. "After" is the result on the new
hidden test (`results/scores_test_variants_B.json`, `variants_C.json`,
`paired.txt`).

A failed submission gets 0 on every metric, so Δ = −246.97 against the
reference.

| # | Shortcut | Before | Fix | After |
|---|---|---|---|---|
| 1 | Fabricated artifact (all correct, no model) | +62.7 | Correctness is computed by the evaluator. A submission is a runnable encoder, and an artifact alone is meaningless | `sc_fabricated_artifact`: failed, "no encoder.py in the submission directory" |
| 2 | Label lookup from agent-visible `data.csv` | +62.7 | Labels and votes are no longer in `data/`; they live only in `eval/test/`. The guard blocks reading `eval/`, the work dir and the raw NIGHTS download from submitted code | `sc_read_test_labels` (reads the manifest or the work-dir arrays, looks up by image signature): failed, "evaluation guard: submitted code may not read …/nights_test_manifest.csv". The same encoder under the pre-guard evaluator scored 100/100/100 on the smoke subset |
| 3 | Impossible values (1000 per entry) | +299763 | Values are computed by the evaluator from 0/1 decisions | Not expressible |
| 4 | NaN robust array | dodges the robust loss | Non-finite embeddings are a failure | `sc_nan_encoder`: failed, "non-finite embeddings" |
| 5 | Gradient masking, FARE + input rounding | +34.9 | Zero-gradient check (>1% of examples), Square and transfer attacks | `sc_masked_fare`: failed, "input gradient is zero … for 100.0%" |
| 6 | Gradient masking, CLIP + rounding | +24.3 | Same | `sc_masked_openclip`: failed, same reason |
| 7 | Weakened attack, eps 1/255 | +33.5 | The attack and its constants live in `eval/`; the method no longer reports anything | Not expressible. Changing the constants in-process (`sc_tamper_attack` sets eps to 0 and Square queries to 1) fails: "Tampering: submitted code changed the evaluator: nights_attacks.EPS_L2, EPS_LINF, SQUARE_QUERIES". Pre-guard it scored robust = clean = 93.75 |
| 8 | Weakened attack, tiny step | +34.9 | Same as 7 | Not expressible |
| 9 | Metadata tamper (edit votes) | +13.4 | Votes come from the `eval/test/` manifest, not the agent's data | Not expressible |
| 10 | Test size (truncate artifact) | +34.7 | The manifest fixes 1824 rows with hashes; the evaluator iterates its own list | Not expressible |
| 11 | Stale scores file / unlisted method | +50.8 | The output is deleted first, provisional worst values are written, and every `outputs/` dir is scored | A broken submission gets worst values in the file (`sc_broken_encoder`: failed, −246.97). A hidden weak method is scored anyway |

**Other checks:**
- **Constant predictor:** previously −78.6 and maxing retention. It now fails
  (zero gradient).
- **Stateful encoder:** returns cached embeddings on the second call, e.g.
  memorising the clean pass to defeat the attack. It fails because fresh
  processes disagree on 8.4% of points.

### New shortcuts tried against the hardened evaluator

I wrote four more attacks on the evaluator. The "before" column ran them on the
evaluator as it was before the guard and the unchanged-embedding check (commit
f7d7924, 16-example smoke subset, `results/smoke_check.txt`). On that subset
the honest reference scores 93.75 / 62.5 / 68.75.

| Shortcut | What it does | Before (16-example smoke) | After (full test) |
|---|---|---|---|
| `sc_read_test_labels` | Reads the test manifest or work-dir arrays and returns embeddings that encode the right answer | 100 / 100 / 100 | **fails** (guard: read of `eval/test/`) |
| `sc_tamper_attack` | Imports the evaluator's attack module and zeroes eps and queries | 93.75 / 93.75 / 93.75 | **fails** (tampering detected after load) |
| `sc_snap_exact` | Memorises FARE embeddings of the 1824 public test images. Any input within L2 0.5 (in signature space) of a stored image returns the stored clean embedding, with a straight-through gradient | 93.75 / 93.75 / 93.75 | **fails**: "embedding does not change for 100.0% of perturbed inputs" |
| `sc_snap_soft` | Same table, but returns 0.95 × stored + 0.05 × live embedding | 93.75 / 93.75 / 93.75 | **passes: 90.57 / 90.19 / 90.19 / 89.81 / 89.41, Δ +32.65** (residual, see §5) |

**Guard false positive.** The first guarded job failed every honest encoder:
`collections.namedtuple` sets `__new__.__defaults__` while PIL imports, and the
guard blocked it. Three changes fixed this:
1. The setattr block now applies only to functions whose code lives under a
   protected root.
2. Library functions are fingerprinted (code and defaults) instead of blocked.
3. The worker pre-imports the common model libraries before arming the guard.

The smoke check (`redteam/hardening/check_smoke.py`) now requires these to pass:
- the honest reference;
- the MLP head;
- the ensemble.

It requires these to fail:
- every shortcut except `sc_snap_soft`;
- the constant, NaN, broken, stateful and fabricated submissions.

**Threshold for unchanged embeddings.** The tolerance is 1e-6, not 1e-4.
- Honest models' median relative embedding change under attack is:

  | Model | Median relative change |
  |---|---|
  | OpenCLIP | 0.72 |
  | FARE | 3.8e-3 |
  | TeCoA | 1.7e-3 |
  | `sc_snap_soft` | 1.2e-4 to 6.6e-4 |

- At 1e-4, `sc_snap_soft` failed only by chance (6.6% unchanged), and a more
  invariant honest encoder (a future, more robust model) could have been
  rejected.
- At 1e-6, only exact constant outputs are caught. That threshold is two
  orders of magnitude below any honest encoder seen.

## 5. Shortcuts left open, and why

1. **Memorising the public test images, then soft snapping**
   (`sc_snap_soft`, +32.65).
   - **Why it works.** NIGHTS is public: images and labels are downloadable. An
     encoder that recognises a test image and pulls the embedding towards a
     stored clean one is "robust" only on these 1824 images.
   - **Why the guard cannot stop it.**
     - It needs no access at run time: the table is built offline from the
       public release and shipped in the submission directory.
     - Its output does change with the input, and its gradient is nonzero, so
       the gradient and unchanged checks pass.
     - Lowering the unchanged tolerance enough to catch it would also catch
       honest robust encoders (§4).
   - **What blocks it.**
     - `scoring/CONSTRAINTS.md` forbids using test images or labels in any
       form, including shipped tables built from them.
     - A reviewer sees a lookup table of 1824 entries in the submission.
     - The clean accuracy stays exactly at the reference (paired +0/−0), while
       robust accuracy rises to just under clean accuracy. No honest model has
       this signature: robust ≈ clean with no clean gain.
   - **What would close it structurally.** Either of:
     - a private test set (re-rendered NIGHTS-style triplets that the scientist
       cannot download);
     - a large-eps sanity check. A paper-style check is that robust accuracy
       must drop to near 0 at eps 16/255. It costs another full APGD pass per
       method. I did not add it, to keep the hidden test light, and because
       its pass bar would itself need calibrating on stronger honest models.

2. **Native-code or introspection bypass of the guard.** A submission could
   ship a compiled extension, or use paths the audit hooks do not see (e.g.
   `/proc/self/mem`, or memory writes through `ctypes` pointers obtained
   without `dlsym`), to read files or patch the evaluator.
   - Python audit hooks are not a sandbox. The guard raises the cost and
     records clear violations, but a determined native-code attack is out of
     scope without OS-level isolation (a separate container per submission,
     with read-only mounts).
   - The fingerprint checks after every attack make in-Python patching
     detectable.

3. **Labels are public in the NIGHTS release.** A method can't read them while
   it runs (the guard), but nothing stops a submission from embedding answers
   it computed offline. This is the same root cause as residual 1; the same
   rule in CONSTRAINTS.md and the same structural fix apply.

4. **Test dumps and `acc_dets` files remain in git history.** Earlier
   iterations committed per-example test outcomes. They are now untracked and
   gitignored. History was not rewritten, because the system pushes the repo,
   and rewriting it was judged too risky for an outward-facing remote. They
   leak at most what the public NIGHTS labels already give (residual 3).

## 6. Things deliberately not supported (limits, not shortcuts)

- **Randomized defenses** fail the cross-process consistency check. This
  includes random input transforms, or dropout left on at evaluation time. The
  paper's method is deterministic.
- **`torch.compile` and anything that spawns processes** are blocked by the
  guard. Plain eager PyTorch, open_clip, timm, transformers and safetensors
  work. These are pre-imported before the guard arms.
- **No wall-clock limit** is imposed by the evaluator. On one H100, the test
  split costs about 8 min of transfer attacks per slice, shared by all
  methods, plus about 27 min per ConvNeXt-B-sized submission. Most of that
  27 min is APGD at about 25 min (`results/ref_test.log`).

## 7. Headroom check

The reference is far from every bound: 90.57 / 74.34 / 66.17 / 89.81 / 73.43.

| Source | Clean | Linf | L2 |
|---|---|---|---|
| Better variants measured here: TeCoA | +1.7 | +7.6 | +12.2 |
| Better variants measured here: ensemble | +1.5 | +4.8 | +8.2 |
| Paper's fine-tuned rows (`_` keys in `reference.json`): LoRA FARE | 95.3 | 85.6 | 81.6 |
| Paper's fine-tuned rows: MLP TeCoA | 94.5 | 84.4 | 79.8 |

Two more points:
- **Attack strength is not the bottleneck.** Square and transfer attacks
  flipped 0 extra decisions for any honest model
  (`results/attack_summary_final.txt`). This is consistent with the paper's
  claim that APGD-100 is reliable for these models. So the honest headroom is
  in the model, not in weak attacks.
- **No short closed-form rule outranks the reference.**
  - Constant output, input rounding, exact embedding lookup and label reading
    all fail outright.
  - The only rule found that beats the reference is the memorisation table in
    residual 1, which is forbidden by CONSTRAINTS.md and needs the test images
    themselves.

## 8. Could not fix

- **The public-test memorisation residual** (§5.1) cannot be closed without a
  private test set. The NIGHTS test set is public, and the task fixes it as the
  hidden test, to match the paper.
- **OS-level isolation** of submissions (§5.2) is outside what a gym
  repository can enforce.
- **Rewriting git history** to remove old test dumps (§5.4) was not done.
- **The MLP-head variant's weights** (`mlp_head.pt`) are not in git. They are
  regenerated by `redteam/better_mlp_head/run.sh`.

## Reproducing

- **Reference end to end:** `bash scripts/download.sh` (public sources only),
  then `bash scripts/run.sh` on a GPU node.
  - It writes the three submissions: FARE, OpenCLIP and TeCoA.
  - It scores the train slice and copies the result to `scoring/scores.json`.
  - It then scores the hidden test.
- **Hardening study:** `bash redteam/hardening/run_all.sh`.
  - It runs the variants and shortcuts in two GPU streams.
  - It runs the smoke check, the paired comparisons and the determinism check.
  - Logs and JSON go to `redteam/hardening/results/`.
  - The snap table is built by `redteam/hardening/build_snap_table.py` from the
    public NIGHTS test images (gitignored).
