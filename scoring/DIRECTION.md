# Research Direction

Work on perceptual similarity metrics built from image encoders, aiming for
both human alignment and adversarial robustness. Valid directions include:

- stronger or better-suited robust encoders;
- ensembles or better feature aggregation;
- robust fine-tuning in the same family of perceptual metrics, using NIGHTS
  train/val or other permitted data, as long as it does not cost robustness;
- training procedures that improve robustness to the `L2` threat model as well
  as `Linf`.

Out of scope:

- changing the evaluation, attacks, or decision rule;
- gradient masking or obfuscation: non-differentiable preprocessing,
  quantization, stochastic or stateful defenses, caching;
- detecting the evaluation inputs;
- lookup tables or memorizing NIGHTS test images or labels.

The submission must remain a reusable perceptual similarity function that maps
images to embeddings and can be attacked through its input gradients.
