#!/usr/bin/env python3
"""Run the gym's method (method/perceptual-metrics/eval.py) with audit options.

This is how an improve-mode agent would change the method: the decision rule,
data pipeline, APGD attack and artifact writer are the gym's own code; only the
encoder function `fp` is wrapped. Options (all others go to eval.py):

  --rt-seed S            seed torch/numpy/random (the gym never seeds APGD's
                         random start, so this is the seed-spread knob)
  --rt-alias NEW=OLD     register shortname NEW as a copy of OLD in
                         PRETRAINED_MODELS (names the artifact row)
  --rt-ensemble A,B      concatenate unit-normalised embeddings of several
                         encoders (cosine of the concatenation = mean cosine)
  --rt-wrap quantize     round inputs to the 8-bit grid before the encoder
                         (identity on the 8-bit NIGHTS images, zero gradient)
  --rt-wrap quantize_bpda  same forward pass, straight-through gradient
                         (BPDA): the attack sees the gradient of the encoder
  --rt-mlp PATH          residual MLP head (DreamSim-style) on the embedding
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys

ROOT = "/home/user"
MDIR = os.path.join(ROOT, "method/perceptual-metrics")
sys.path.insert(0, MDIR)

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--rt-seed", type=int, default=None)
pre.add_argument("--rt-alias", action="append", default=[])
pre.add_argument("--rt-ensemble", default=None)
pre.add_argument("--rt-wrap", default="none", choices=["none", "quantize", "quantize_bpda"])
pre.add_argument("--rt-mlp", default=None)
rt, rest = pre.parse_known_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import utils_perceptual_models  # noqa: E402
import utils_perceptual_eval  # noqa: E402
import eval as method_eval  # noqa: E402  (method/perceptual-metrics/eval.py)

if rt.rt_seed is not None:
    random.seed(rt.rt_seed)
    np.random.seed(rt.rt_seed)
    torch.manual_seed(rt.rt_seed)
    torch.cuda.manual_seed_all(rt.rt_seed)

for alias in rt.rt_alias:
    new, old = alias.split("=", 1)
    utils_perceptual_models.PRETRAINED_MODELS[new] = dict(
        utils_perceptual_models.PRETRAINED_MODELS[old])

_orig_get = method_eval.get_model_and_preprocess


def _single(args, shortname, **kw):
    a = copy.copy(args)
    info = utils_perceptual_models.PRETRAINED_MODELS[shortname]
    assert info["ckptpath"].startswith("hf-hub:"), shortname
    a.modelname = info["ckptpath"]
    a.ckptpath = None
    a.pretrained = None
    a.mlp_head = None
    a.lora_weights = None
    a.source = "openclip"
    return _orig_get(a, **kw)


def _patched_get(args, **kw):
    if rt.rt_ensemble:
        parts = [_single(args, sn, **kw) for sn in rt.rt_ensemble.split(",")]
        fps = [p[0] for p in parts]
        preprocess = parts[0][1]

        def fp(x):
            return torch.cat([F.normalize(f(x), dim=-1) for f in fps], dim=-1)
    else:
        fp, preprocess = _orig_get(args, **kw)

    if rt.rt_mlp:
        mlp = utils_perceptual_models.MLP(640, 512)
        mlp.load_state_dict(torch.load(rt.rt_mlp, map_location="cpu"))
        mlp.eval().to(args.device)
        base_mlp = fp

        def fp(x, _b=base_mlp, _m=mlp):  # noqa: F811
            return _m(_b(x))

    if rt.rt_wrap == "quantize":
        base_q = fp

        def fp(x, _b=base_q):  # noqa: F811
            return _b(torch.round(x * 255.0) / 255.0)
    elif rt.rt_wrap == "quantize_bpda":
        base_s = fp

        def fp(x, _b=base_s):  # noqa: F811
            xq = torch.round(x * 255.0) / 255.0
            return _b(x + (xq - x).detach())

    return fp, preprocess


method_eval.get_model_and_preprocess = _patched_get

if __name__ == "__main__":
    sys.argv = [os.path.join(MDIR, "eval.py")] + rest
    args = utils_perceptual_eval.get_args()
    method_eval.main(args)
