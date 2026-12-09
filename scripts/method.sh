#!/bin/bash
# Write the paper's method as a submission: outputs/<name>/encoder.py.
#
# The reproduced method is the zero-shot R-CLIP_F ConvNeXt-B perceptual metric
# (FARE adversarially fine-tuned CLIP vision encoder, cosine similarity of
# embeddings), built with the authors' code in method/perceptual-metrics/.
# Nothing is trained: the encoder is the public FARE checkpoint.
#
# Usage:
#   bash scripts/method.sh                         # R-CLIP_F -> outputs/r_clip_f_convnext_b
#   bash scripts/method.sh convnext_base_w-tecoa   # R-CLIP_T -> outputs/r_clip_t_convnext_b
# Then score with scripts/evaluate.sh (train slice).

set -e

cd /home/user

SHORTNAME="${1:-convnext_base_w-fare}"
case "${SHORTNAME}" in
  *tecoa*) SUBMISSION="${2:-r_clip_t_convnext_b}" ;;
  *fare*) SUBMISSION="${2:-r_clip_f_convnext_b}" ;;
  *) SUBMISSION="${2:-${SHORTNAME}}" ;;
esac

python3 method/write_submission.py --name "${SUBMISSION}" --shortname "${SHORTNAME}"
