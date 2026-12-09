"""Review probe: R-CLIP_F (FARE ConvNeXt-B) with flip test-time averaging.

The embedding is the mean of the FARE embeddings of the image and its horizontal mirror, fully
differentiable and deterministic, so every evaluator attack runs through both views."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402


class _FlipTTA(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        return 0.5 * (self.enc(x) + self.enc(x.flip(3)))


def load_encoder(device):
    return _FlipTTA(build_encoder(['convnext_base_w-fare'], device)).eval()
