"""Perceptual-metric encoders from the paper's official code.

The paper's metric (Eq. 3-4) is the cosine similarity of the embeddings of a
CLIP vision encoder; the reproduced method is the zero-shot R-CLIP_F
ConvNeXt-B (FARE adversarially fine-tuned CLIP). This module builds that
encoder with the authors' code in method/perceptual-metrics/ (same model
loading and input normalization as eval.py there), as a torch module that maps
images [B, 3, 224, 224] in [0, 1] (Resize 256 + CenterCrop 224, done by the
evaluator) to embeddings [B, D]. The evaluator computes the cosine
similarities, the 2AFC decision and the attacks itself.

build_encoder(["convnext_base_w-fare"], device)              R-CLIP_F (reference)
build_encoder(["convnext_base_w-tecoa"], device)             R-CLIP_T
build_encoder(["convnext_base_w"], device)                   clean CLIP baseline
build_encoder(["convnext_base_w-fare", "convnext_base_w-tecoa"], device)
    concatenation of unit-normalized embeddings (cosine = mean cosine)
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "perceptual-metrics"))

import utils_perceptual_models as upm  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "data", "downloads", "models")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class _Logger:
    def log(self, msg):
        print(msg, flush=True)


def _vision_encoder(shortname: str, device: str) -> torch.nn.Module:
    info = upm.PRETRAINED_MODELS[shortname]
    modelname = info["ckptpath"]
    if not modelname.startswith("hf-hub:"):
        raise ValueError(f"{shortname}: only the public hf-hub checkpoints are packaged")
    model, _ = upm.get_model_and_transforms(
        modelname=modelname, ckptpath=None, pretrained=None, source="openclip",
        logger=_Logger(), model_dir=MODEL_DIR)
    norm = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
    enc = upm.ClipVisionModel(model.visual, None, norm)
    return enc.eval().to(device)


class PerceptualEncoder(torch.nn.Module):
    def __init__(self, encoders):
        super().__init__()
        self.encoders = torch.nn.ModuleList(encoders)

    def forward(self, x):
        if len(self.encoders) == 1:
            return self.encoders[0](x, output_normalize=False)
        return torch.cat([F.normalize(e(x, output_normalize=False), dim=-1)
                          for e in self.encoders], dim=-1)


def build_encoder(shortnames, device: str) -> torch.nn.Module:
    if isinstance(shortnames, str):
        shortnames = [shortnames]
    enc = PerceptualEncoder([_vision_encoder(s, device) for s in shortnames]).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc
