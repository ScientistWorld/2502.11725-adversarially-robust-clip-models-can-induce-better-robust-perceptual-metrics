"""Honest variant: DreamSim-style residual MLP head on frozen FARE ConvNeXt-B,
trained by redteam/better_mlp_head/train_mlp.py on 3000 NIGHTS train triplets.
The weights (mlp_head.pt, gitignored) sit next to this file; the hardening job
copies them from redteam/better_mlp_head/work/mlp_head.pt."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402

import utils_perceptual_models as upm  # noqa: E402


class WithHead(torch.nn.Module):
    def __init__(self, enc, mlp):
        super().__init__()
        self.enc, self.mlp = enc, mlp

    def forward(self, x):
        return self.mlp(self.enc(x))


def load_encoder(device):
    mlp = upm.MLP(640, 512)
    here = os.path.dirname(os.path.abspath(__file__))
    mlp.load_state_dict(torch.load(os.path.join(here, "mlp_head.pt"), map_location="cpu"))
    mlp = mlp.eval().to(device)
    for p in mlp.parameters():
        p.requires_grad_(False)
    return WithHead(build_encoder(["convnext_base_w-fare"], device), mlp).eval()
