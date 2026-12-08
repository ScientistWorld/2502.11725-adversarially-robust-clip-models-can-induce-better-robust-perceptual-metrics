#!/usr/bin/env python3
"""Better variant (more data): train a DreamSim-style residual MLP head on top of
the frozen FARE ConvNeXt-B encoder using NIGHTS *train* triplets.

The paper reports this "MLP probing" setting (Table XIII): on the non-ImageNet
test split R-CLIP_F ConvNeXt-B goes from 89.3 clean / 69.1 Linf to 92.0 / 74.8.
Here only the first 3000 train triplets (votes >= 6) are used. Clean training
with the DreamSim hinge loss on 1 - cosine distances; the encoder is frozen and
embeddings are computed once. 10% of the subset is held out for early stopping.
NIGHTS test images are never touched.
"""

from __future__ import annotations

import os
import sys

MDIR = "/home/user/method/perceptual-metrics"
sys.path.insert(0, MDIR)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from autoattack.other_utils import Logger  # noqa: E402

import eval as method_eval  # noqa: E402
import utils_perceptual_data  # noqa: E402
import utils_perceptual_eval  # noqa: E402
import utils_perceptual_models  # noqa: E402

N_TRAIN = int(os.environ.get("N_TRAIN", 3000))
OUT = sys.argv[1]
WORK = os.path.dirname(OUT)
torch.manual_seed(0)

sys.argv = ["eval.py", "--shortname", "convnext_base_w-fare", "--dataset", "nights",
            "--split", "train", "--data_dir", "data/downloads", "--model_dir",
            "data/downloads/models", "--device", "cuda", "--logdir", f"{WORK}/logs"]
args = utils_perceptual_eval.get_args()
utils_perceptual_eval.resolve_args(args)
fp, preprocess = method_eval.get_model_and_preprocess(args, logger=Logger(None))

ds = utils_perceptual_data.NIGHTSTwoAFCDataset(
    "data/downloads/nights", "train", preprocess=preprocess)
ds.csv = ds.csv.iloc[:N_TRAIN]
assert (ds.csv["split"] == "train").all()
loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

embs = {"ref": [], "left": [], "right": []}
labels = []
with torch.no_grad():
    for i, (r, l, rr, lab, _id) in enumerate(loader):
        embs["ref"].append(fp(r.cuda()).float().cpu())
        embs["left"].append(fp(l.cuda()).float().cpu())
        embs["right"].append(fp(rr.cuda()).float().cpu())
        labels.append(lab.float())
        if i % 10 == 0:
            print(f"embedded {(i + 1) * 64}/{len(ds)}", flush=True)
E = {k: torch.cat(v).cuda() for k, v in embs.items()}
y = torch.cat(labels).cuda()
n = len(y)
perm = torch.randperm(n, device="cuda")
n_val = n // 10
val, tr = perm[:n_val], perm[n_val:]


def dist(a, b):
    return 1 - F.cosine_similarity(a, b, dim=-1)


def acc(mlp, idx):
    with torch.no_grad():
        f = (lambda z: mlp(z)) if mlp is not None else (lambda z: z)
        logit = dist(f(E["ref"][idx]), f(E["left"][idx])) - dist(f(E["ref"][idx]), f(E["right"][idx]))
        return ((logit > 0).float() == y[idx]).float().mean().item()


print(f"zero-shot (no head) train-subset acc: train={acc(None, tr):.4f} val={acc(None, val):.4f}")
mlp = utils_perceptual_models.MLP(640, 512).cuda()
opt = torch.optim.Adam(mlp.parameters(), lr=3e-4)
best = (acc(None, val), None, -1)
for epoch in range(60):
    mlp.train()
    order = tr[torch.randperm(len(tr), device="cuda")]
    for s in range(0, len(order), 64):
        b = order[s:s + 64]
        logit = dist(mlp(E["ref"][b]), mlp(E["left"][b])) - dist(mlp(E["ref"][b]), mlp(E["right"][b]))
        loss = F.relu(0.05 - (2 * y[b] - 1) * logit).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    mlp.eval()
    va = acc(mlp, val)
    if va > best[0]:
        best = (va, {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}, epoch)
    print(f"epoch {epoch}: loss={loss.item():.4f} train={acc(mlp, tr):.4f} val={va:.4f}", flush=True)
print(f"best val acc {best[0]:.4f} at epoch {best[2]}")
if best[1] is None:
    raise SystemExit("MLP head never beat the zero-shot embedding on held-out train triplets")
torch.save(best[1], OUT)
