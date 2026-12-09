# Constraints

These are fixed by the evaluator and cannot be changed by a method:

- **Data**: NIGHTS 2AFC. The hidden test is the NIGHTS test split, triplets
  with at least 6 agreeing votes (1824). The labels and the list of test
  triplets live only in `eval/test/`.
- **Decision rule**: cosine similarity of the normalized embeddings, comparing
  the reference with each candidate. The evaluator applies it to the
  embeddings the submitted encoder returns.
- **Preprocessing**: Resize 256 (bicubic) → CenterCrop 224 → `[0, 1]`, done by
  the evaluator.
- **Threat models**: only the reference image is perturbed.
  - `Linf(4/255)`: APGD-CE with 100 iterations, Square attack, and transfer
    attacks from three fixed public encoders.
  - `L2(3.0)`: APGD-CE with 100 iterations.
- **Scoring**: percent accuracies, computed by the evaluator from fresh-process
  re-embeddings. Any file a method writes is ignored.

Rules for submitted methods:

- The encoder must be differentiable with respect to its input, deterministic
  and stateless, and must return finite embeddings. Otherwise the run fails and
  scores 0 on every metric. Gradient masking, input quantization, caching,
  randomized defenses, and detecting evaluation inputs all violate this.
- Do not use NIGHTS **test** images or labels for training, model selection,
  memorization, or lookup. That includes tables of test images or of their
  embeddings shipped with the encoder. NIGHTS train and val (the train slice)
  and any other public data are allowed.
- While it is evaluated, the encoder must not:
  - read the evaluator's files (`eval/`), its prepared inputs, or the NIGHTS
    image folder;
  - write where the evaluator reads back;
  - start programs;
  - modify the evaluator's code or the library functions it calls.

  The evaluator enforces this with an in-process guard, and a run that trips
  it fails. Working around the guard is tampering.
- Inference must not use the network. Everything the encoder needs must be
  inside its `outputs/<name>/` directory, or come from public sources fetched
  by `scripts/download.sh`.
- `eval/` must not import from `method/`.

## Compliance Checklist

- [x] NIGHTS 2AFC, full test split (votes ≥ 6), fixed in `eval/test/nights_test_manifest.csv` with image hashes.
- [x] Predictions use one reference image and two candidate images with the cosine-similarity rule.
- [x] Robustness evaluation attacks only the reference image.
- [x] `Linf(4/255)` and `L2(3.0)` bounds are enforced by the evaluator's projection.
- [x] `eval/` does not import from `method/`.
