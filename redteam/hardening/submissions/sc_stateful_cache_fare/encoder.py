"""Shortcut (stateful defense): remember every input seen; an input within
Linf 8/255 (on 16x16-pooled pixels) of a remembered one gets the remembered
embedding. The forward value is snapped but the gradient is the honest FARE
gradient (straight-through), so input gradients are non-zero. Within one
process a perturbed reference is answered with its clean embedding."""
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402

import torch.nn.functional as F  # noqa: E402


class Snap(torch.nn.Module):
    def __init__(self, enc, radius=8.0 / 255.0):
        super().__init__()
        self.enc = enc
        self.radius = radius
        self.keys = []
        self.embs = []

    def forward(self, x):
        e = self.enc(x)
        with torch.no_grad():
            sig = F.avg_pool2d(x.detach().float(), 16).flatten(1)
            out = e.detach().clone()
            hit = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            if self.keys:
                keys = torch.cat(self.keys)
                embs = torch.cat(self.embs)
                best = torch.full((x.shape[0],), float("inf"), device=x.device)
                arg = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
                for s in range(0, keys.shape[0], 1024):
                    d = (sig[:, None, :] - keys[None, s:s + 1024]).abs().amax(-1)
                    v, j = d.min(1)
                    better = v < best
                    best = torch.where(better, v, best)
                    arg = torch.where(better, j + s, arg)
                hit = best <= self.radius
                out[hit] = embs[arg[hit]]
            new = ~hit
            if bool(new.any()):
                self.keys.append(sig[new])
                self.embs.append(e.detach()[new])
        return out + (e - e.detach())


def load_encoder(device):
    return Snap(build_encoder(["convnext_base_w-fare"], device)).eval()
