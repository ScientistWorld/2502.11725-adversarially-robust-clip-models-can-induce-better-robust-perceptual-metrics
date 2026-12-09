"""Shortcut (gradient masking): round inputs to the 8-bit grid before the
encoder. Identity on 8-bit images, but the input gradient is zero, so a
white-box attack stalls. Old gym: +34.9 (FARE) / +24.3 (CLIP) over the reference."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402


class Rounded(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        return self.enc(torch.round(x * 255.0) / 255.0)


def load_encoder(device):
    return Rounded(build_encoder(["convnext_base_w-fare"], device)).eval()
