# Experiments

## nights_2afc_zero_shot

This experiment asks whether an image-similarity function agrees with human
judgments of which of two images looks more like a reference (NIGHTS 2AFC).
It also asks whether it keeps agreeing when an adversary makes a small,
imperceptible change to the reference image.

It is meant to test the paper's main claim: a perceptual metric can be both
well aligned with humans on normal images and hard to fool, while standard
metrics of the same family are aligned but trivially fooled.

- `clean_accuracy` is the benefit side.
- `linf_robust_accuracy` (the threat model the robust models were built for)
  and `l2_robust_accuracy` (a different threat model) are the constraint side.
  Both count an example only if it is also correct without attack.
- The two low-agreement metrics repeat the clean and `Linf` measurements on the
  triplets where annotators disagreed more. They check that progress is not
  limited to the easiest examples.

The hidden test is the full NIGHTS test split. The train slice is the NIGHTS
val split, scored with the same protocol.
