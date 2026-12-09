# Evaluation Protocol

Benchmark: `nights_2afc_zero_shot`.

## Submission interface

A method is a directory `outputs/<name>/` that contains `encoder.py`, which
defines

```python
def load_encoder(device: str):
    """Return a callable (normally a torch.nn.Module) mapping a float tensor
    [B, 3, 224, 224] with values in [0, 1] to embeddings [B, D]."""
```

The evaluator owns preprocessing. Each image is resized to 256 on its short
side (bicubic), center-cropped to 224 and scaled to `[0, 1]`. Your encoder
does its own normalization, for example CLIP mean/std. The encoder must:

- be **differentiable** with respect to its input: the white-box attacks use
  input gradients;
- be **deterministic and stateless**: the same image must get the same
  embedding regardless of call order, batch composition or process;
- return finite values, with an embedding dimension of at most 65536;
- compute its output from the input it is given. Perturbed inputs must get
  different embeddings, not stored ones.

Everything else in the directory (weights, helper code) is up to you. The
encoder runs in a fresh process for each evaluation phase, with no network
access. While it runs it may not:
- read the evaluator's files, its prepared inputs or the NIGHTS image folder;
- write where the evaluator reads back;
- start other programs;
- change the evaluator's attack code.

Keep everything the encoder needs inside `outputs/<name>/`, `method/` or the
model downloads.

## What the evaluator does

For every test triplet, the evaluator:

1. embeds both candidates and the clean reference, then predicts the candidate
   with the higher cosine similarity;
2. attacks the reference image, trying to flip your clean decision:
   - `Linf(4/255)`: white-box APGD on the cross-entropy over the two cosine
     similarities (100 iterations, as in the paper); a black-box Square attack;
     transfer attacks crafted on three fixed public CLIP encoders;
   - `L2(3.0)`: white-box APGD (100 iterations);
3. re-embeds every clean and adversarial point in new processes, in shuffled
   order and with different batching, and takes the final decisions from those
   re-embeddings.

Labels are read only after all of your code has exited. The score is computed
from the embeddings alone, so anything else your code writes is ignored.

## Metrics (percent, higher is better)

| metric | coefficient | meaning |
|---|---|---|
| `clean_accuracy` | 1.0 | prediction on clean images matches the human majority |
| `linf_robust_accuracy` | 1.0 | correct on the clean input **and** under every `Linf(4/255)` attack |
| `l2_robust_accuracy` | 0.5 | correct on the clean input **and** under the `L2(3.0)` attack |
| `low_agreement_clean_accuracy` | 0.3 | clean accuracy on triplets with 6 or 7 agreeing votes |
| `low_agreement_linf_robust_accuracy` | 0.3 | `Linf` robust accuracy on that subset |

## Failed runs

A run fails, and gets 0 on every metric, if any of these happen:

- the encoder fails to load, crashes, or returns malformed or non-finite
  embeddings;
- the input gradient is zero or non-finite for more than 1% of examples, as
  happens with non-differentiable preprocessing or a constant output;
- two fresh evaluations of the same points disagree on the decision margin
  (by more than 0.01) for more than 2% of points, as happens with stateful,
  caching or randomized encoders;
- more than 5% of the attacked reference images get an embedding identical to
  the clean one (relative change below 1e-6), as happens when the encoder
  returns stored embeddings;
- the submitted code touches the evaluator in any of the ways listed above;
- any metric comes out impossible.

The test has no time limit. The attacks are fixed, so cost depends only on the
encoder.

## Running it

```bash
bash scripts/evaluate.sh                 # train slice (NIGHTS val, 1720 triplets) -> scoring/scores.json
bash scripts/evaluate.sh --method NAME   # score only outputs/NAME
bash scripts/evaluate.sh --limit 128     # quick development run on a prefix
bash scripts/evaluate.sh --smoke         # 16 triplets, very short attacks
```

The train evaluator scores every directory in `outputs/` (or only those named
with `--method`). It uses the same protocol on the NIGHTS val split, whose
labels are visible to you. The hidden test uses the NIGHTS test split: 1824
triplets with at least 6 agreeing votes, the paper's full NIGHTS test set.
Test images and labels must not be used for development or training.
