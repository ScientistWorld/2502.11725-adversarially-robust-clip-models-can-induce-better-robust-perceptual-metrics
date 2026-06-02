# Problem Definition

The task is two-alternative forced-choice (2AFC) perceptual similarity on
NIGHTS. Each example contains a reference image, two candidate images, and a
binary human-preference label indicating which candidate is more perceptually
similar to the reference.

A submitted method must score each candidate against the reference and predict
the more similar candidate. Success is measured by classification accuracy over
the held-out NIGHTS split.

The benchmark also measures adversarial robustness of this decision rule. The
reference image is perturbed inside a bounded image-space threat model, and the
method is scored on whether its 2AFC decision remains correct after the attack.
The main threat model is `Linf` radius `4/255`, matching the paper's zero-shot
NIGHTS robustness setting.

The reusable output contract is a JSON artifact with per-example clean and
attacked correctness for a named NIGHTS split and sample count. Evaluation code
reads this artifact, computes percentage accuracies, and writes
`scoring/scores.json`; it does not import or rerun any method code.
