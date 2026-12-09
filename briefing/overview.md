# Overview

The paper shows that adversarially robust CLIP vision encoders make better
perceptual similarity metrics. On NIGHTS 2AFC, robust CLIP ConvNeXt-B encoders
match human similarity judgments more often than the clean CLIP model. They
also stay accurate when the reference image is adversarially perturbed, while
the clean CLIP metric is almost completely broken by such perturbations.

The gym measures both sides of that claim on the paper's full NIGHTS test set.
The evaluator runs all the attacks itself, against the submitted encoder. A
method has to improve human alignment without giving up robustness, and
improve robustness without giving up alignment.
