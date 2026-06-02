# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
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

The reusable output contract is a JSON artifact with clean and attacked
accuracies for a named NIGHTS split and sample count. Evaluation code reads this
artifact and writes `scoring/scores.json`; it does not import or rerun any method
code.
