# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

This paper shows that adversarially robust CLIP vision encoders can serve as
better perceptual similarity metrics. The core claim is that robust CLIP
ConvNeXt-B encoders improve NIGHTS 2AFC clean accuracy while also retaining high
accuracy under adversarial perturbations, unlike standard CLIP metrics that are
almost completely brittle.

The workspace reproduces the zero-shot NIGHTS 2AFC setting with the paper's
cosine-similarity decision rule and APGD robustness evaluation. The benchmark
tracks both clean accuracy and `Linf(4/255)` robust accuracy so future agents
must improve the clean-and-robust tradeoff rather than only one side.
