# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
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
fine-tuned with FARE. The workspace uses the paper authors' public evaluation
code and a public Hugging Face FARE ConvNeXt-B checkpoint, with a small patch so
OpenCLIP loads the checkpoint directly from the local/downloaded Hugging Face
cache.

For adversarial evaluation, the method attacks the 2AFC decision with APGD on a
cross-entropy loss over the two candidate similarities. The attack perturbs the
reference image inside the configured threat model (`Linf`, epsilon `4/255` for
the core run), then the same cosine-similarity decision rule is evaluated on the
perturbed reference.

The method implementation lives in `method/perceptual-metrics/`. The wrapper
`scripts/method.sh` runs the zero-shot NIGHTS experiment and calls
`scripts/evaluate.sh` to convert the saved accuracy dictionary into
`scoring/scores.json`.
