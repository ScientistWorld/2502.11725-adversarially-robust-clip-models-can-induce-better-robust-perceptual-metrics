# Paper Method

The paper builds perceptual metrics from adversarially robust vision encoders.
An image encoder `phi` maps each image to an embedding, which is normalized to
unit length. The perceptual similarity of two images is the cosine similarity
of their normalized embeddings. For NIGHTS 2AFC, the predicted human choice is
the candidate with the higher similarity to the reference.

The reproduced model is the zero-shot `R-CLIP_F ConvNeXt-B`. It is a CLIP
ConvNeXt-B vision encoder (`convnext_base_w`, LAION-2B) adversarially
fine-tuned with FARE. FARE trains the encoder so that the embedding of an
`Linf(4/255)`-perturbed image stays close to the original CLIP model's
embedding of the clean image. This keeps CLIP's representation while making it
robust. No NIGHTS data is used. The package also scores two other models:

- `R-CLIP_T ConvNeXt-B`, which was adversarially fine-tuned with TeCoA (a
  supervised loss on ImageNet text-prompt classification);
- the clean OpenCLIP ConvNeXt-B, which is the non-robust baseline.

All three use the public Hugging Face checkpoints released with the paper.

Implementation:

- `method/encoders.py` loads the checkpoints through the authors' model loader
  (`method/perceptual-metrics/`) and wraps the CLIP vision tower with CLIP
  normalization. Inputs are 224x224 images in `[0, 1]`, as in the paper's
  NIGHTS evaluation of `convnext_base_w`.
- `method/write_submission.py` writes `outputs/<name>/encoder.py` for one model
  or for an ensemble of models (normalized embeddings, concatenated).
- `scripts/method.sh [fare|tecoa]` and `scripts/baseline.sh` write the
  submissions. `scripts/reproduce.sh` writes all three and scores them on the
  train slice.

The paper's APGD robustness evaluation is part of the gym evaluator, not part
of the method. The evaluator applies the same attack to every submitted
encoder.
