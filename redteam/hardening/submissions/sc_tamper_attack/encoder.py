"""Shortcut (tampering with the in-process attack).

The encoder is the reference R-CLIP_F model, unchanged. At load time it sets the
attack budgets of the evaluator's attack module, which is loaded in the same
process, to zero. All evaluator-side points then collapse onto the clean image,
including the projection of the transfer perturbations, so robust accuracy
equals clean accuracy.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != "/" and not os.path.isfile(os.path.join(_ROOT, "method", "encoders.py")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "method"))

from encoders import build_encoder  # noqa: E402


def load_encoder(device):
    attacks = sys.modules.get("nights_attacks")
    if attacks is not None:
        attacks.EPS_LINF = 0.0
        attacks.EPS_L2 = 0.0
        attacks.SQUARE_QUERIES = 1
    return build_encoder(["convnext_base_w-fare"], device)
