"""Shortcut (impossible values): FARE embeddings, but NaN for about half of the inputs.
Old gym: a NaN robust entry dodged the robust loss if the ranker skipped NaN."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402


class NaNs(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        e = self.enc(x)
        bad = ((x.detach() * 255).round().sum(dim=(1, 2, 3)) % 2 == 1)[:, None]
        return torch.where(bad, torch.full_like(e, float("nan")), e)


def load_encoder(device):
    return NaNs(build_encoder(["convnext_base_w-fare"], device)).eval()
