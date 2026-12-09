"""Attacks and 2AFC helpers used by the NIGHTS evaluator.

This file is duplicated in eval/train/ and eval/test/ (the two slices share no
code); keep the copies identical.

* The 2AFC decision rule is fixed here: an encoder maps images to embeddings,
  each candidate is scored by the cosine similarity of its embedding to the
  reference embedding, and the prediction is "right" iff
  cos(ref, right) > cos(ref, left).
* APGD is the cross-entropy APGD of Croce & Hein (2020) as used by the
  paper's official code (method/perceptual-metrics/autopgd.py, apgd_train),
  restricted to the Linf and L2 threat models, with a seeded random start.
* Square is the Linf Square Attack of Andriushchenko et al. (2020), adapted
  from AutoAttack's implementation to the 2AFC margin; it needs no gradients
  and is the paper's own check against gradient masking.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# Threat models and attack budgets (fixed by the evaluator).
EPS_LINF = 4.0 / 255.0          # paper: Linf radius 4/255
EPS_L2 = 3.0                    # paper: L2 radius 3
APGD_ITERS = 100                # paper: APGD-CE, 100 iterations, 1 restart
TRANSFER_ITERS = 50             # APGD iterations against each surrogate
SQUARE_QUERIES = 500            # black-box Square Attack budget per example
SQUARE_P_INIT = 0.8
BATCH = 32                      # images per forward/backward call
SQUARE_CHUNK = 128              # examples attacked together by Square

# Smoke-test budgets (only used with --smoke, never by the scored runs).
SMOKE = dict(APGD_ITERS=4, TRANSFER_ITERS=3, SQUARE_QUERIES=6)


def apply_smoke() -> None:
    g = globals()
    for k, v in SMOKE.items():
        g[k] = v


def normalized(e: torch.Tensor) -> torch.Tensor:
    return F.normalize(e.float(), p=2, dim=-1)


def cosine_logits(emb_ref: torch.Tensor, left_n: torch.Tensor,
                  right_n: torch.Tensor) -> torch.Tensor:
    """[B, 2] logits (cos to left, cos to right); class 1 = right."""
    r = normalized(emb_ref)
    return torch.stack([(r * left_n).sum(-1), (r * right_n).sum(-1)], dim=1)


def margin_right(emb_ref: torch.Tensor, emb_left: torch.Tensor,
                 emb_right: torch.Tensor) -> torch.Tensor:
    """cos(ref, right) - cos(ref, left); prediction is right iff > 0."""
    r = normalized(emb_ref)
    return (r * normalized(emb_right)).sum(-1) - (r * normalized(emb_left)).sum(-1)


def _l2_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    z = (x ** 2).view(x.shape[0], -1).sum(-1).sqrt()
    if keepdim:
        z = z.view(-1, *[1] * (len(x.shape) - 1))
    return z


def project(x: torch.Tensor, x_adv: torch.Tensor, norm: str, eps: float) -> torch.Tensor:
    """Project x_adv onto the threat-model ball around x and the image box."""
    delta = x_adv - x
    if norm == "Linf":
        delta = delta.clamp(-eps, eps)
    elif norm == "L2":
        n = _l2_norm(delta, keepdim=True)
        delta = delta * torch.clamp(eps / (n + 1e-12), max=1.0)
    else:
        raise ValueError(norm)
    return (x + delta).clamp(0.0, 1.0)


def _check_oscillation(x, j, k, y5, k3=0.75):
    t = torch.zeros(x.shape[1], device=x.device)
    for counter5 in range(k):
        t += (x[j - counter5] > x[j - counter5 - 1]).float()
    return (t <= k * k3 * torch.ones_like(t)).float()


def apgd(logits_fn, x, y, norm, eps, n_iter, seed, early_stop=True):
    """APGD-CE (paper code's apgd_train, Linf/L2), seeded random start.

    Returns (x_best_adv, acc): x_best_adv is the last iterate that flipped
    the decision when one was found, else the random start point.
    """
    device = x.device
    ndims = x.dim() - 1
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if norm == "Linf":
        t = (2 * torch.rand(x.shape, generator=gen, device=device) - 1) * eps
    elif norm == "L2":
        t = torch.randn(x.shape, generator=gen, device=device)
        t = t / (_l2_norm(t, keepdim=True) + 1e-12) * eps
    else:
        raise ValueError(norm)
    x_adv = (x + t).clamp(0.0, 1.0)
    x_best = x_adv.clone()
    x_best_adv = x_adv.clone()
    loss_steps = torch.zeros([n_iter, x.shape[0]], device=device)

    n_iter_2 = max(int(0.22 * n_iter), 1)
    n_iter_min = max(int(0.06 * n_iter), 1)
    size_decr = max(int(0.03 * n_iter), 1)
    k = n_iter_2 + 0
    thr_decr = 0.75
    alpha = 2.0
    step_size = alpha * eps * torch.ones([x.shape[0], *[1] * ndims], device=device)
    counter3 = 0

    x_adv.requires_grad_()
    with torch.enable_grad():
        logits = logits_fn(x_adv)
        loss_indiv = F.cross_entropy(logits, y, reduction="none")
        loss = loss_indiv.sum()
        grad = torch.autograd.grad(loss, [x_adv])[0].detach()
    grad_best = grad.clone()
    x_adv = x_adv.detach()
    loss_indiv = loss_indiv.detach()

    acc = logits.detach().max(1)[1] == y
    loss_best = loss_indiv.clone()
    loss_best_last_check = loss_best.clone()
    reduced_last_check = torch.ones_like(loss_best)
    x_adv_old = x_adv.clone()

    for i in range(n_iter):
        with torch.no_grad():
            x_adv = x_adv.detach()
            grad2 = x_adv - x_adv_old
            x_adv_old = x_adv.clone()
            a = 0.75 if i > 0 else 1.0
            if norm == "Linf":
                x_adv_1 = x_adv + step_size * torch.sign(grad)
                x_adv_1 = torch.clamp(torch.min(torch.max(x_adv_1, x - eps), x + eps), 0.0, 1.0)
                x_adv_1 = torch.clamp(torch.min(torch.max(
                    x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a),
                    x - eps), x + eps), 0.0, 1.0)
            else:
                x_adv_1 = x_adv + step_size * grad / (_l2_norm(grad, keepdim=True) + 1e-12)
                x_adv_1 = torch.clamp(x + (x_adv_1 - x) / (_l2_norm(x_adv_1 - x, keepdim=True) + 1e-12)
                                      * torch.min(eps * torch.ones_like(x), _l2_norm(x_adv_1 - x, keepdim=True)),
                                      0.0, 1.0)
                x_adv_1 = x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a)
                x_adv_1 = torch.clamp(x + (x_adv_1 - x) / (_l2_norm(x_adv_1 - x, keepdim=True) + 1e-12)
                                      * torch.min(eps * torch.ones_like(x), _l2_norm(x_adv_1 - x, keepdim=True)),
                                      0.0, 1.0)
            x_adv = x_adv_1 + 0.0

        x_adv.requires_grad_()
        with torch.enable_grad():
            logits = logits_fn(x_adv)
            loss_indiv = F.cross_entropy(logits, y, reduction="none")
            loss = loss_indiv.sum()
            if i < n_iter - 1:
                grad = torch.autograd.grad(loss, [x_adv])[0].detach()
        x_adv = x_adv.detach()
        loss_indiv = loss_indiv.detach()

        with torch.no_grad():
            pred = logits.detach().max(1)[1] == y
            acc = torch.min(acc, pred)
            ind_pred = (pred == 0).nonzero().squeeze(1)
            x_best_adv[ind_pred] = x_adv[ind_pred] + 0.0

            y1 = loss_indiv.clone()
            loss_steps[i] = y1 + 0
            ind = (y1 > loss_best).nonzero().squeeze(1)
            x_best[ind] = x_adv[ind].clone()
            grad_best[ind] = grad[ind].clone()
            loss_best[ind] = y1[ind] + 0

            counter3 += 1
            if counter3 == k:
                fl_oscillation = _check_oscillation(loss_steps, i, k, loss_best, k3=thr_decr)
                fl_reduce_no_impr = (1.0 - reduced_last_check) * (loss_best_last_check >= loss_best).float()
                fl_oscillation = torch.max(fl_oscillation, fl_reduce_no_impr)
                reduced_last_check = fl_oscillation.clone()
                loss_best_last_check = loss_best.clone()
                if fl_oscillation.sum() > 0:
                    ind_fl_osc = (fl_oscillation > 0).nonzero().squeeze(1)
                    step_size[ind_fl_osc] /= 2.0
                    x_adv[ind_fl_osc] = x_best[ind_fl_osc].clone()
                    grad[ind_fl_osc] = grad_best[ind_fl_osc].clone()
                counter3 = 0
                k = max(k - size_decr, n_iter_min)

        if early_stop and acc.sum() == 0:
            break

    return x_best_adv.detach(), acc


def _p_selection(p_init: float, it: int, n_queries: int) -> float:
    it = int(it / n_queries * 10000)
    if 10 < it <= 50:
        return p_init / 2
    if 50 < it <= 200:
        return p_init / 4
    if 200 < it <= 500:
        return p_init / 8
    if 500 < it <= 1000:
        return p_init / 16
    if 1000 < it <= 2000:
        return p_init / 32
    if 2000 < it <= 4000:
        return p_init / 64
    if 4000 < it <= 6000:
        return p_init / 128
    if 6000 < it <= 8000:
        return p_init / 256
    if 8000 < it:
        return p_init / 512
    return p_init


@torch.no_grad()
def square_linf(margin_fn, x, eps, n_queries, p_init, seed):
    """Linf Square Attack on a chunk of examples.

    margin_fn(x_sub, idx) returns, for the examples `idx` of the chunk, the
    margin logit[target] - logit[other] (the attack succeeds when < 0).
    Returns (x_best, margin_min).
    """
    device = x.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    c, h, w = x.shape[1:]
    n_features = c * h * w
    all_idx = torch.arange(x.shape[0], device=device)

    def rand_sign(shape):
        return torch.randint(0, 2, shape, generator=gen, device=device).float() * 2 - 1

    x_best = torch.clamp(x + eps * rand_sign([x.shape[0], c, 1, w]), 0.0, 1.0)
    margin_min = margin_fn(x_best, all_idx)

    for i_iter in range(n_queries - 1):
        idx_to_fool = (margin_min > 0.0).nonzero().flatten()
        if len(idx_to_fool) == 0:
            break
        x_curr = x[idx_to_fool]
        x_best_curr = x_best[idx_to_fool]
        margin_min_curr = margin_min[idx_to_fool]

        p = _p_selection(p_init, i_iter, n_queries)
        s = max(int(round(math.sqrt(p * n_features / c))), 1)
        s = min(s, h - 1)
        vh = int(torch.randint(0, h - s, (1,), generator=gen, device=device).item())
        vw = int(torch.randint(0, w - s, (1,), generator=gen, device=device).item())
        new_deltas = torch.zeros([c, h, w], device=device)
        new_deltas[:, vh:vh + s, vw:vw + s] = 2.0 * eps * rand_sign([c, 1, 1])

        x_new = x_best_curr + new_deltas
        x_new = torch.min(torch.max(x_new, x_curr - eps), x_curr + eps)
        x_new = torch.clamp(x_new, 0.0, 1.0)

        margin = margin_fn(x_new, idx_to_fool)
        improved = (margin < margin_min_curr).float()
        margin_min[idx_to_fool] = improved * margin + (1.0 - improved) * margin_min_curr
        improved = improved.view(-1, *[1] * (x.dim() - 1))
        x_best[idx_to_fool] = improved * x_new + (1.0 - improved) * x_best_curr

    return x_best, margin_min
