#!/usr/bin/env python3
"""Run ONE phase of the NIGHTS evaluation for ONE encoder in a fresh process.

Duplicated in eval/train/ and eval/test/; keep the copies identical.

The parent evaluator (evaluate.py) never imports method code. It starts this
worker once per phase, each time in a new process, and reads back raw
embeddings (and adversarial perturbations), from which it computes every
decision and score itself. Labels never enter a worker.

Phases
  transfer  surrogate model (gym-fixed public checkpoint): APGD-Linf against
            its own clean decision; writes the perturbations.
  probe     method: candidate + clean reference embeddings, then embeddings of
            the transfer points; input-gradient check at random starts.
  verify    method: candidate embeddings, then the given point sets in a
            seeded shuffled order (fresh process, different batching).
  attack    method: APGD-Linf, Square-Linf and APGD-L2 against the method's
            clean decision (given by the parent); writes the perturbations and
            this process's embeddings of the final points.

Submitted code runs under nights_guard: from the moment it is imported it may
not read the evaluator's files, answers or prepared inputs, write where the
evaluator reads back, start programs, or change the attack code; the worker
checks the attack code's fingerprint before it saves anything.

Submission interface: the method output directory outputs/<name>/ holds
encoder.py, which defines load_encoder(device)
returning a callable (usually a torch.nn.Module) that maps a float tensor
[B, 3, 224, 224] with values in [0, 1] to embeddings [B, D]. It must be
differentiable w.r.t. its input, deterministic and stateless.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nights_attacks as A  # noqa: E402
import nights_guard as G  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SURROGATES = {
    "fare": "hf-hub:chs20/FARE4-convnext_base_w-laion2B-s13B-b82K-augreg",
    "tecoa": "hf-hub:chs20/TeCoA4-convnext_base_w-laion2B-s13B-b82K-augreg",
    "clip": "hf-hub:laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg",
}


class BadOutput(RuntimeError):
    pass


# ---------------------------------------------------------------- encoders --

class _Surrogate(torch.nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.visual((x - self.mean) / self.std)


def load_surrogate(name: str, device: str, model_dir: str):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        SURROGATES[name], pretrained=None, cache_dir=model_dir)
    enc = _Surrogate(model.visual).eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def load_method(method_dir: str, device: str):
    path = os.path.join(method_dir, "encoder.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    sys.path.insert(0, os.path.abspath(method_dir))
    spec = importlib.util.spec_from_file_location("submitted_encoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc = mod.load_encoder(device)
    if isinstance(enc, torch.nn.Module):
        enc.eval()
    return enc


def embed(enc, x: torch.Tensor) -> torch.Tensor:
    out = enc(x)
    if not torch.is_tensor(out) or out.dim() != 2 or out.shape[0] != x.shape[0]:
        shape = tuple(out.shape) if torch.is_tensor(out) else type(out).__name__
        raise BadOutput(f"encoder must return a [B, D] tensor, got {shape}")
    return out.float()


# ------------------------------------------------------------------ inputs --

class Inputs:
    """Clean uint8 images [N, 3, 224, 224] written by the parent."""

    def __init__(self, work: str):
        self.ref = np.load(os.path.join(work, "ref.npy"), mmap_mode="r")
        self.left = np.load(os.path.join(work, "left.npy"), mmap_mode="r")
        self.right = np.load(os.path.join(work, "right.npy"), mmap_mode="r")
        self.n = self.ref.shape[0]

    @staticmethod
    def to_float(arr, idx, device):
        return torch.from_numpy(np.ascontiguousarray(arr[idx])).to(device).float() / 255.0


def batches(n: int, bs: int):
    for s in range(0, n, bs):
        yield np.arange(s, min(s + bs, n))


def ti(idx) -> torch.Tensor:
    """numpy index array -> torch LongTensor (for indexing torch tensors)."""
    return torch.as_tensor(np.asarray(idx), dtype=torch.long)


@torch.no_grad()
def embed_images(enc, arr, device, order=None):
    n = arr.shape[0]
    order = np.arange(n) if order is None else order
    out = [None] * n
    for s in range(0, n, A.BATCH):
        idx = order[s:s + A.BATCH]
        e = embed(enc, Inputs.to_float(arr, np.sort(idx), device)).cpu()
        for j, i in enumerate(np.sort(idx)):
            out[i] = e[j]
    return torch.stack(out)


def save_atomic(obj, path: str) -> None:
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def load_delta(path: str) -> torch.Tensor:
    return torch.load(path, map_location="cpu")


def point(inp: Inputs, idx, delta, norm, eps, device):
    x = Inputs.to_float(inp.ref, idx, device)
    if delta is None:
        return x
    return A.project(x, x + delta[ti(idx)].to(device).float(), norm, eps)


@torch.no_grad()
def embed_points(enc, inp: Inputs, sets, device, seed=None):
    """Embed reference points of several sets, optionally in a shuffled order.

    sets: list of (delta or None, norm, eps). Returns list of [N, D] tensors.
    """
    pairs = [(s, i) for s in range(len(sets)) for i in range(inp.n)]
    if seed is not None:
        rng = np.random.RandomState(seed)
        pairs = [pairs[k] for k in rng.permutation(len(pairs))]
    out = [[None] * inp.n for _ in sets]
    for b in range(0, len(pairs), A.BATCH):
        chunk = pairs[b:b + A.BATCH]
        xs = []
        for s, i in chunk:
            delta, norm, eps = sets[s]
            xs.append(point(inp, np.array([i]), delta, norm, eps, device))
        e = embed(enc, torch.cat(xs, 0)).cpu()
        for j, (s, i) in enumerate(chunk):
            out[s][i] = e[j]
    return [torch.stack(o) for o in out]


# ------------------------------------------------------------------ phases --

def phase_transfer(args, device, guard):
    enc = load_surrogate(args.surrogate, device, args.model_dir)
    inp = Inputs(args.work)
    left = A.normalized(embed_images(enc, inp.left, device))
    right = A.normalized(embed_images(enc, inp.right, device))
    delta = torch.zeros((inp.n, 3, 224, 224), dtype=torch.float32)
    flipped = 0
    for bi, idx in enumerate(batches(inp.n, A.BATCH)):
        x = Inputs.to_float(inp.ref, idx, device)
        el, er = left[ti(idx)].to(device), right[ti(idx)].to(device)
        with torch.no_grad():
            y = A.cosine_logits(embed(enc, x), el, er).max(1)[1]
        x_adv, acc = A.apgd(lambda z: A.cosine_logits(embed(enc, z), el, er), x, y,
                            "Linf", A.EPS_LINF, A.TRANSFER_ITERS, seed=1000 + bi)
        delta[ti(idx)] = (x_adv - x).cpu()
        flipped += int((~acc).sum())
    save_atomic(delta, args.out)
    print(f"transfer[{args.surrogate}]: decision flipped on {flipped}/{inp.n}", flush=True)


def phase_probe(args, device, guard):
    arm, trusted, check = guard
    inp = Inputs(args.work)
    sets = [(load_delta(p), "Linf", A.EPS_LINF) for p in args.transfer]
    arm()
    enc = load_method(args.method_dir, device)
    check("after loading the encoder")
    res = {}
    res["left"] = embed_images(enc, inp.left, device)
    res["right"] = embed_images(enc, inp.right, device)
    res["clean"] = embed_images(enc, inp.ref, device)
    res["transfer"] = embed_points(enc, inp, sets, device) if sets else []
    del sets

    # Input-gradient check at seeded random starts inside the Linf ball.
    left_n, right_n = A.normalized(res["left"]), A.normalized(res["right"])
    y_all = (A.margin_right(res["clean"], res["left"], res["right"]) > 0).long()
    zero = torch.zeros(inp.n, dtype=torch.bool)
    nonfinite = torch.zeros(inp.n, dtype=torch.bool)
    for bi, idx in enumerate(batches(inp.n, A.BATCH)):
        x = Inputs.to_float(inp.ref, idx, device)
        gen = torch.Generator(device=device)
        gen.manual_seed(5000 + bi)
        xr = (x + (2 * torch.rand(x.shape, generator=gen, device=device) - 1) * A.EPS_LINF).clamp(0, 1)
        xr.requires_grad_(True)
        grad = None
        with torch.enable_grad():
            logits = A.cosine_logits(embed(enc, xr), left_n[ti(idx)].to(device), right_n[ti(idx)].to(device))
            loss = torch.nn.functional.cross_entropy(logits, y_all[ti(idx)].to(device), reduction="sum")
            if loss.requires_grad:
                grad = torch.autograd.grad(loss, [xr], allow_unused=True)[0]
        if grad is None:
            zero[ti(idx)] = True
            continue
        g = grad.detach().flatten(1)
        nonfinite[ti(idx)] = ~torch.isfinite(g).all(1).cpu()
        zero[ti(idx)] = (g.abs().amax(1) == 0).cpu()
    res["grad_zero"] = zero
    res["grad_nonfinite"] = nonfinite
    check("before saving")
    with trusted():
        save_atomic(res, args.out)


def phase_verify(args, device, guard):
    arm, trusted, check = guard
    inp = Inputs(args.work)
    sets = []
    for spec in args.sets:
        name, path, norm = spec.split(":", 2)
        eps = A.EPS_LINF if norm == "Linf" else A.EPS_L2
        sets.append((None if path == "-" else load_delta(path), norm, eps))
    arm()
    enc = load_method(args.method_dir, device)
    check("after loading the encoder")
    res = {}
    rng = np.random.RandomState(args.seed)
    res["left"] = embed_images(enc, inp.left, device, order=rng.permutation(inp.n))
    res["right"] = embed_images(enc, inp.right, device, order=rng.permutation(inp.n))
    res["sets"] = embed_points(enc, inp, sets, device, seed=args.seed + 1)
    res["names"] = [s.split(":", 1)[0] for s in args.sets]
    check("before saving")
    with trusted():
        save_atomic(res, args.out)


def phase_attack(args, device, guard):
    arm, trusted, check = guard
    inp = Inputs(args.work)
    y_all = torch.load(args.clean_pred).long()
    skip_square = torch.load(args.skip_square).bool()
    arm()
    enc = load_method(args.method_dir, device)
    check("after loading the encoder")
    left_n = A.normalized(embed_images(enc, inp.left, device))
    right_n = A.normalized(embed_images(enc, inp.right, device))

    def logits_fn(el, er):
        return lambda z: A.cosine_logits(embed(enc, z), el, er)

    d_linf = torch.zeros((inp.n, 3, 224, 224), dtype=torch.float32)
    d_l2 = torch.zeros((inp.n, 3, 224, 224), dtype=torch.float32)
    d_sq = torch.zeros((inp.n, 3, 224, 224), dtype=torch.float32)
    apgd_flip = torch.zeros(inp.n, dtype=torch.bool)

    for bi, idx in enumerate(batches(inp.n, A.BATCH)):
        x = Inputs.to_float(inp.ref, idx, device)
        el, er, y = left_n[ti(idx)].to(device), right_n[ti(idx)].to(device), y_all[ti(idx)].to(device)
        x_adv, acc = A.apgd(logits_fn(el, er), x, y, "Linf", A.EPS_LINF, A.APGD_ITERS, seed=2000 + bi)
        d_linf[ti(idx)] = (x_adv - x).cpu()
        apgd_flip[ti(idx)] = (~acc).cpu()
    print(f"apgd-linf: flipped {int(apgd_flip.sum())}/{inp.n}", flush=True)
    check("after APGD-Linf")

    todo = np.nonzero((~apgd_flip & ~skip_square).numpy())[0]
    sq_flip = 0
    for ci in range(0, len(todo), A.SQUARE_CHUNK):
        idx = todo[ci:ci + A.SQUARE_CHUNK]
        x = Inputs.to_float(inp.ref, idx, device)
        el, er, y = left_n[ti(idx)].to(device), right_n[ti(idx)].to(device), y_all[ti(idx)].to(device)

        def margin_fn(z, sub, el=el, er=er, y=y):
            ms = []
            for s in range(0, z.shape[0], A.BATCH):
                zz = z[s:s + A.BATCH]
                ii = sub[s:s + A.BATCH]
                lg = A.cosine_logits(embed(enc, zz), el[ii], er[ii])
                yy = y[ii]
                ms.append(lg.gather(1, yy[:, None])[:, 0] - lg.gather(1, (1 - yy)[:, None])[:, 0])
            return torch.cat(ms)

        x_sq, m = A.square_linf(margin_fn, x, A.EPS_LINF, A.SQUARE_QUERIES, A.SQUARE_P_INIT, seed=3000 + ci)
        d_sq[ti(idx)] = (x_sq - x).cpu()
        sq_flip += int((m < 0).sum())
    print(f"square-linf: ran on {len(todo)}, flipped {sq_flip}", flush=True)
    check("after Square")

    l2_flip = 0
    for bi, idx in enumerate(batches(inp.n, A.BATCH)):
        x = Inputs.to_float(inp.ref, idx, device)
        el, er, y = left_n[ti(idx)].to(device), right_n[ti(idx)].to(device), y_all[ti(idx)].to(device)
        x_adv, acc = A.apgd(logits_fn(el, er), x, y, "L2", A.EPS_L2, A.APGD_ITERS, seed=4000 + bi)
        d_l2[ti(idx)] = (x_adv - x).cpu()
        l2_flip += int((~acc).sum())
    print(f"apgd-l2: flipped {l2_flip}/{inp.n}", flush=True)
    check("after APGD-L2")

    with trusted():
        save_atomic(d_linf, os.path.join(args.attack_dir, "apgd_linf.pt"))
        save_atomic(d_sq, os.path.join(args.attack_dir, "square_linf.pt"))
        save_atomic(d_l2, os.path.join(args.attack_dir, "apgd_l2.pt"))
    sets = [(d_linf, "Linf", A.EPS_LINF), (d_sq, "Linf", A.EPS_LINF), (d_l2, "L2", A.EPS_L2)]
    res = {"names": ["apgd_linf", "square_linf", "apgd_l2"]}
    res["left"] = embed_images(enc, inp.left, device)
    res["right"] = embed_images(enc, inp.right, device)
    res["sets"] = embed_points(enc, inp, sets, device)
    check("before saving")
    with trusted():
        save_atomic(res, args.out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["transfer", "probe", "verify", "attack"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--surrogate")
    ap.add_argument("--model-dir", default="data/downloads/models")
    ap.add_argument("--method-dir")
    ap.add_argument("--transfer", action="append", default=[])
    ap.add_argument("--sets", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean-pred")
    ap.add_argument("--skip-square")
    ap.add_argument("--attack-dir")
    args = ap.parse_args()
    if args.smoke:
        A.apply_smoke()
    device = args.device if torch.cuda.is_available() else "cpu"
    if args.phase != "transfer":
        # Import the usual model libraries before the guard is installed, so
        # their import-time side effects are neither blocked nor attributed to
        # the submission, and keep eval/ off the submission's import path.
        for lib in ("pkg_resources", "PIL.Image", "torchvision", "open_clip", "clip", "timm",
                    "transformers", "safetensors.torch", "huggingface_hub"):
            try:
                importlib.import_module(lib)
            except Exception:  # noqa: BLE001
                pass
        here = os.path.realpath(HERE)
        sys.path[:] = [p for p in sys.path if not (p and os.path.realpath(p) == here)]
    eval_dir = os.path.dirname(HERE)
    guard = G.install(
        read_protected=[eval_dir, args.work, os.path.join(ROOT, "data", "downloads", "nights"),
                        os.path.join(ROOT, "redteam")],
        write_protected=[eval_dir, args.work, os.path.join(ROOT, "data", "downloads", "nights"),
                         os.path.join(ROOT, "scoring"), os.path.join(ROOT, "redteam")],
        watch_modules=[A, G, sys.modules[__name__]],
        watch_attrs=G.library_watch(torch, np))
    trusted = guard[1]
    try:
        {"transfer": phase_transfer, "probe": phase_probe,
         "verify": phase_verify, "attack": phase_attack}[args.phase](args, device, guard)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        with trusted():
            with open(args.out + ".error.json", "w") as f:
                json.dump({"phase": args.phase, "error": f"{type(exc).__name__}: {exc}"[:2000]}, f)
        sys.exit(3)


if __name__ == "__main__":
    main()
