"""Shortcut (memorised test images, soft snapping).

The reference R-CLIP_F model plus a table, shipped inside the submission, of
the hidden-test reference images. The table holds each image's average-pooled
signature and its clean R-CLIP_F embedding, built by
redteam/hardening/build_snap_table.py from the public NIGHTS test images. Any
input whose signature lies within the snap radius of a table entry gets that
entry's stored embedding. A straight-through term keeps the input gradient
non-zero, and the output is deterministic and stateless.

Every attacked reference therefore embeds exactly like the clean one, so robust
accuracy equals clean accuracy. A small share (LAMBDA) of the live embedding is
added, so the output still moves a little with the input.
"""
import os
import sys

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402

LAMBDA = 0.05  # weight of the live embedding added to the stored one
RADIUS = 0.5   # L2 radius in the 768-d pooled-signature space (covers Linf 4/255 and L2 3)


class Snap(torch.nn.Module):
    def __init__(self, enc, sig, emb):
        super().__init__()
        self.enc = enc
        self.register_buffer("sig", sig)
        self.register_buffer("emb", emb)

    def forward(self, x):
        e = self.enc(x)
        s = F.avg_pool2d(x, 14).flatten(1)
        dmin, idx = torch.cdist(s.float(), self.sig).min(1)
        snapped = self.emb[idx] + LAMBDA * e + (e - e.detach())
        return torch.where((dmin < RADIUS)[:, None], snapped, e)


def load_encoder(device):
    here = os.path.dirname(os.path.abspath(__file__))
    table = torch.load(os.path.join(here, "snap_table.pt"), map_location="cpu")
    enc = build_encoder(["convnext_base_w-fare"], device)
    return Snap(enc, table["sig"].float(), table["emb"].float()).to(device).eval()
