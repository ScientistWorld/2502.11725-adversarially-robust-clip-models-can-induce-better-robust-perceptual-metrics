#!/usr/bin/env python3
"""Check that the evaluator's fixed preprocessing equals the paper code's.

The paper code (method/perceptual-metrics) feeds the ConvNeXt-B models with
open_clip's preprocessing with CenterCrop(256) replaced by CenterCrop(224) and
the normalization moved into the model. The evaluators (eval/*/evaluate.py)
now own that step (Resize 256 bicubic + CenterCrop 224 -> [0, 1]).
"""
import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, "/home/user/eval/test")
import evaluate as E  # noqa: E402  (eval/test/evaluate.py)

_, _, pre = open_clip.create_model_and_transforms(
    "hf-hub:chs20/FARE4-convnext_base_w-laion2B-s13B-b82K-augreg", pretrained=None,
    cache_dir="/home/user/data/downloads/models")
pre.transforms[1] = transforms.CenterCrop(224)
pre.transforms = pre.transforms[:-1]
print("paper-code preprocessing:", pre)
rows = list(csv.DictReader(open("/home/user/eval/test/nights_test_manifest.csv")))[:12]
mx = 0.0
for r in rows:
    for k in ("ref_path", "left_path", "right_path"):
        p = Path("/home/user/data/downloads/nights") / r[k]
        a = pre(Image.open(p))
        b = torch.from_numpy(E._preprocess(p).astype(np.float32) / 255.0)
        assert a.shape == b.shape, (a.shape, b.shape)
        mx = max(mx, float((a - b).abs().max()))
print(f"max |paper-code - evaluator| over {3 * len(rows)} images: {mx:.3g}")
print("PREPROCESS_MATCH" if mx == 0.0 else "PREPROCESS_MISMATCH")
