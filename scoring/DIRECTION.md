# Research Direction

Work within perceptual similarity metrics for 2AFC image judgments and their
adversarial robustness. Valid improvements include stronger robust encoders,
better feature aggregation, robust fine-tuning in the same perceptual-metric
family, or attack/evaluation refinements that preserve the NIGHTS task.

Do not replace the benchmark with a supervised classifier trained only to solve
the labels, a hardcoded lookup table, or an evaluator-specific shortcut. The
method should remain a reusable perceptual similarity function that scores image
pairs and can be attacked through its image features.
