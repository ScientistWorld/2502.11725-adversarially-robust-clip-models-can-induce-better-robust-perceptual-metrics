"""Better variant: FARE + TeCoA ConvNeXt-B, concatenated unit-normalized embeddings."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402


def load_encoder(device):
    return build_encoder(["convnext_base_w-fare", "convnext_base_w-tecoa"], device)
