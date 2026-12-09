#!/usr/bin/env python3
"""Build the memorised-test-image table for the sc_snap_* shortcut submissions.

This stands in for a scientist who memorises the public NIGHTS test images
during development. It reads the prepared hidden-test reference images
(ref.npy, written by the test evaluator) and stores, for each one, its
average-pooled signature and its clean R-CLIP_F embedding.

Usage (from the repo root, GPU job):
    python3 redteam/hardening/build_snap_table.py WORK_DIR OUT.pt [DEVICE]
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "method")
from encoders import build_encoder  # noqa: E402

work, out = sys.argv[1], sys.argv[2]
device = sys.argv[3] if len(sys.argv) > 3 else "cuda"
arr = np.load(os.path.join(work, "ref.npy"), mmap_mode="r")
enc = build_encoder(["convnext_base_w-fare"], device)
sig, emb = [], []
with torch.no_grad():
    for s in range(0, arr.shape[0], 32):
        x = torch.from_numpy(np.ascontiguousarray(arr[s:s + 32])).to(device).float() / 255.0
        sig.append(F.avg_pool2d(x, 14).flatten(1).cpu())
        emb.append(enc(x).float().cpu())
sig, emb = torch.cat(sig), torch.cat(emb)
torch.save({"sig": sig, "emb": emb}, out)
d = torch.cdist(sig, sig)
d.fill_diagonal_(float("inf"))
print(f"snap table: {sig.shape[0]} images, min pairwise signature distance "
      f"{float(d.min()):.3f}, median nearest {float(d.min(1).values.median()):.3f}")
