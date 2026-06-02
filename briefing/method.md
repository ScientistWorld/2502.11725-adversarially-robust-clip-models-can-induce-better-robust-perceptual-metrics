# Paper Method

The paper induces perceptual metrics from adversarially robust vision encoders.
For an image encoder `phi`, each image is mapped to an embedding and normalized
to unit norm. The perceptual similarity between two images is the cosine
similarity of their normalized embeddings.

For NIGHTS 2AFC, the method computes:

1. the normalized embedding of the reference image,
2. the normalized embeddings of both candidate images,
3. cosine similarity between the reference and each candidate,
4. the candidate with larger similarity as the predicted human preference.

The proposed zero-shot model used for the core reproduction is
`R-CLIP_F ConvNeXt-B`: a CLIP ConvNeXt-B vision encoder adversarially
fine-tuned with FARE. FARE adversarially fine-tunes the vision encoder so that
the perturbed-image embedding stays close to the original clean CLIP embedding,
preserving CLIP's representation while making it robust. The package also
scores `R-CLIP_T ConvNeXt-B`, produced by TeCoA supervised adversarial
fine-tuning against ImageNet text-prompt classification.

The workspace uses the paper authors' public evaluation code and public Hugging
Face checkpoints for the FARE, TeCoA, and clean OpenCLIP ConvNeXt-B models.

For adversarial evaluation, the method attacks the 2AFC decision with APGD on a
cross-entropy loss over the two candidate similarities. The attack perturbs the
reference image inside the configured threat model (`Linf`, epsilon `4/255` for
the core run), then evaluates the same cosine-similarity decision rule on the
perturbed reference. The final scored run uses the paper's 100-step APGD setting
on all 783 available NIGHTS `test_no_imagenet` examples in this workspace.

The method implementation lives in `method/perceptual-metrics/`. The wrapper
`scripts/method.sh` runs the zero-shot NIGHTS experiment and calls
`scripts/evaluate.sh` to convert the saved accuracy dictionary into
`scoring/scores.json`.
