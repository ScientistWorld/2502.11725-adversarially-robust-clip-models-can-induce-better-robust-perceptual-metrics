#!/bin/bash
# Write the paper's main baseline as a submission: the clean (not
# adversarially fine-tuned) OpenCLIP ConvNeXt-B encoder with the same cosine
# perceptual metric -> outputs/openclip_convnext_b/encoder.py.
#
# Usage: bash scripts/baseline.sh
# Then score with scripts/evaluate.sh (train slice).

set -e

cd /home/user

python3 method/write_submission.py --name openclip_convnext_b --shortname convnext_base_w
