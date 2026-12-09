# Problem Definition

The task is two-alternative forced-choice (2AFC) perceptual similarity on
NIGHTS. Each example has a reference image, two candidate images, and a human
majority vote saying which candidate looks more like the reference.

You submit an image encoder. The evaluator turns it into a perceptual metric:
it embeds each image, normalizes the embedding, and predicts the candidate whose
cosine similarity to the reference is higher. Success is the fraction of
held-out triplets where that prediction matches the human majority.

The benchmark also measures how robust this decision is to adversarial input.
The evaluator perturbs the reference image inside a small, bounded image-space
threat model and checks whether the decision stays correct. There are two
threat models: `Linf` with radius `4/255` (the main one) and `L2` with radius
`3.0`. The evaluator runs every attack itself, against your encoder, using its
input gradients and black-box queries.

What you can change: the encoder, meaning any function from a batch of
224x224 RGB images in `[0, 1]` to embedding vectors. It may be built from
public pretrained models, fine-tuned on NIGHTS train/val or any other data you
are allowed to use, or ensembled. What you cannot change: the decision rule,
the data, the attacks, and the scoring.
