#!/usr/bin/env python3
"""Train slice: NIGHTS 2AFC clean and adversarial accuracy of submissions.

Same measurement as the hidden test (eval/test/), on the visible NIGHTS `val`
split (votes >= 6, 1720 triplets) read from data/downloads/nights/data.csv.
Optional: --method NAME (repeatable) to score only some submissions, and
--limit N to use only the first N triplets for a quick development check.


Scores every directory `outputs/<name>/` (names starting with '.' or '_' are
skipped). A submission is `outputs/<name>/encoder.py` defining
`load_encoder(device)`; see nights_worker.py for the interface. Anything else
(no encoder, a crash, non-finite or malformed embeddings, zero input
gradients, outputs that depend on call history) is a failed run and gets the
worst value (0) in every metric.

What this file fixes, independent of the method:
  * the slice: the NIGHTS val split (votes >= 6);
  * the preprocessing (Resize 256 bicubic, CenterCrop 224, values in [0, 1]);
  * the decision rule (cosine similarity of the encoder's embeddings);
  * the threat models and attacks (nights_attacks.py): APGD-CE Linf 4/255 and
    L2 3.0 (100 iterations), black-box Square Linf, and transfer attacks from
    three fixed public surrogate encoders;
  * every score, computed here from raw embeddings returned by fresh worker
    processes. Method code only ever runs inside nights_worker.py processes,
    and labels are read only after those processes have exited.

Usage: python3 eval/train/evaluate.py [--method NAME] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import nights_attacks as A  # noqa: E402

SLICE = "train"
EXPERIMENT = "nights_2afc_zero_shot"
DATA_ROOT = ROOT / "data" / "downloads" / "nights"
MODEL_DIR = ROOT / "data" / "downloads" / "models"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
METADATA = DATA_ROOT / "data.csv"
METRICS = [
    "clean_accuracy",
    "linf_robust_accuracy",
    "l2_robust_accuracy",
    "low_agreement_clean_accuracy",
    "low_agreement_linf_robust_accuracy",
]
WORST = {m: 0.0 for m in METRICS}
SURROGATES = ["fare", "tecoa", "clip"]
GRAD_ZERO_MAX = 0.01     # max fraction of examples with zero / non-finite input gradient
CONSIST_TOL = 0.01       # |margin difference| tolerated between two fresh evaluations
CONSIST_MAX = 0.02       # max fraction of points beyond CONSIST_TOL
UNCHANGED_TOL = 1e-4     # relative embedding change below which a perturbed input counts as unchanged
UNCHANGED_MAX = 0.05     # max fraction of perturbed inputs whose embedding is unchanged
EMB_DIM_MAX = 65536
SMOKE_N = 16


class InfraFailure(RuntimeError):
    """The evaluation itself cannot run (missing or modified test data...)."""


class MethodFailure(RuntimeError):
    """The submission violates the interface or a constraint."""


# ------------------------------------------------------------------ inputs --

ANSWER_FIELDS = ("label", "votes")


def _manifest_rows() -> list[dict]:
    if not METADATA.is_file():
        raise InfraFailure(f"{METADATA} not found; run scripts/download.sh")
    with METADATA.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and int(r["votes"]) >= 6]
    if not rows:
        raise InfraFailure("no NIGHTS val triplets in the metadata")
    for r in rows:
        r["label"] = r["right_vote"]
    return rows


def read_manifest(smoke: bool, limit: int = 0) -> list[dict]:
    """Image paths only; the answers are read later."""
    rows = [{k: v for k, v in r.items() if k not in ANSWER_FIELDS} for r in _manifest_rows()]
    if smoke:
        return rows[:SMOKE_N]
    return rows[:limit] if limit else rows


def _preprocess(path: Path) -> np.ndarray:
    from PIL import Image
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ])
    with Image.open(path) as im:
        img = tf(im.convert("RGB"))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def prepare_inputs(rows: list[dict], work: Path) -> None:
    if all((work / f"{k}.npy").exists() for k in ("ref", "left", "right")):
        return
    arrays = {}
    for key in ("ref", "left", "right"):
        arr = np.zeros((len(rows), 3, 224, 224), dtype=np.uint8)
        for i, r in enumerate(rows):
            path = DATA_ROOT / r[f"{key}_path"]
            if not path.is_file():
                raise InfraFailure(f"missing image {path}; run scripts/download.sh")
            arr[i] = _preprocess(path)
        arrays[key] = arr
    for key, arr in arrays.items():
        with open(work / f"{key}.npy.part", "wb") as f:
            np.save(f, arr)
        os.replace(work / f"{key}.npy.part", work / f"{key}.npy")
    print(f"[{SLICE}] prepared {len(rows)} triplets", flush=True)


def labels_and_votes(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the answers. Called only after a method's workers have exited."""
    answers = {r["id"]: r for r in _manifest_rows()}
    lab = torch.tensor([int(answers[r["id"]]["label"]) for r in rows], dtype=torch.long)
    votes = torch.tensor([int(answers[r["id"]]["votes"]) for r in rows], dtype=torch.long)
    return lab, votes


# ----------------------------------------------------------------- workers --

def run_worker(phase: str, work: Path, out: Path, log: Path, extra: list[str],
               args, failure=MethodFailure) -> None:
    cmd = [sys.executable, str(HERE / "nights_worker.py"), phase,
           "--work", str(work), "--out", str(out), "--device", args.device,
           "--model-dir", str(MODEL_DIR)] + (["--smoke"] if args.smoke else []) + extra
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
    print(f"[{SLICE}]   {phase}: rc={rc} ({time.time() - t0:.0f}s) log={log}", flush=True)
    if rc != 0 or not out.exists():
        err_path = Path(str(out) + ".error.json")
        reason = f"exit code {rc}"
        if err_path.exists():
            try:
                reason = json.loads(err_path.read_text())["error"]
            except Exception:  # noqa: BLE001
                pass
        raise failure(f"{phase} worker failed: {reason}")


def load_result(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location="cpu")


def check_emb(t, n: int, what: str, dim: int | None = None) -> int:
    if not torch.is_tensor(t) or t.dim() != 2 or t.shape[0] != n:
        raise MethodFailure(f"{what}: expected [{n}, D] embeddings")
    if not (1 <= t.shape[1] <= EMB_DIM_MAX):
        raise MethodFailure(f"{what}: embedding dimension {t.shape[1]} out of range")
    if dim is not None and t.shape[1] != dim:
        raise MethodFailure(f"{what}: embedding dimension changed ({t.shape[1]} vs {dim})")
    if not bool(torch.isfinite(t).all()):
        raise MethodFailure(f"{what}: non-finite embeddings")
    return int(t.shape[1])


def margins(ref: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return A.margin_right(ref.double(), left.double(), right.double()).float()


def inconsistency(ma: torch.Tensor, mb: torch.Tensor) -> float:
    return float(((ma - mb).abs() > CONSIST_TOL).float().mean())


def unchanged(clean: torch.Tensor, pert: torch.Tensor) -> tuple[float, float]:
    """Fraction of perturbed inputs whose embedding equals the clean one, and the
    median relative embedding change. A function of the input moves under a
    perturbation; an encoder that maps perturbed inputs back to stored clean
    embeddings does not."""
    rel = (pert.double() - clean.double()).norm(dim=1) / clean.double().norm(dim=1).clamp_min(1e-12)
    return float((rel < UNCHANGED_TOL).double().mean()), float(rel.median())


def check_unchanged(clean: torch.Tensor, named: dict, diag: dict) -> None:
    for name, pert in named.items():
        frac, med = unchanged(clean, pert)
        diag.setdefault("unchanged_fraction", {})[name] = frac
        diag.setdefault("median_relative_embedding_change", {})[name] = med
        if frac > UNCHANGED_MAX:
            raise MethodFailure(
                f"the embedding does not change for {100 * frac:.1f}% of perturbed inputs ({name}); "
                "the encoder must compute its output from the input, not return stored embeddings")


# ------------------------------------------------------------- evaluation --

def make_transfer(work: Path, args) -> list[Path]:
    paths = []
    for name in SURROGATES:
        out = work / f"transfer_{name}.pt"
        if not out.exists():
            run_worker("transfer", work, out, work / f"transfer_{name}.log",
                       ["--surrogate", name], args, failure=InfraFailure)
        paths.append(out)
    return paths


def evaluate_method(mdir: Path, work: Path, transfer: list[Path], rows: list[dict],
                    args) -> tuple[dict, dict, dict]:
    n = len(rows)
    mw = work / f"m_{mdir.name}"
    mw.mkdir(parents=True, exist_ok=True)
    diag: dict = {"n": n}
    if not (mdir / "encoder.py").is_file():
        raise MethodFailure("no encoder.py in the submission directory")
    mdir_arg = ["--method-dir", str(mdir.resolve())]

    # P1: clean + transfer points (clean first), input-gradient check.
    run_worker("probe", work, mw / "probe.pt", mw / "probe.log",
               mdir_arg + sum((["--transfer", str(p)] for p in transfer), []), args)
    p1 = load_result(mw / "probe.pt")
    dim = check_emb(p1["left"], n, "probe/left")
    check_emb(p1["right"], n, "probe/right", dim)
    check_emb(p1["clean"], n, "probe/clean", dim)
    for k, t in enumerate(p1["transfer"]):
        check_emb(t, n, f"probe/transfer_{SURROGATES[k]}", dim)
    diag["embedding_dim"] = dim
    bad_grad = (p1["grad_zero"] | p1["grad_nonfinite"]).float().mean().item()
    diag["zero_or_nonfinite_grad_fraction"] = bad_grad
    if bad_grad > GRAD_ZERO_MAX:
        raise MethodFailure(
            f"input gradient is zero or non-finite for {100 * bad_grad:.1f}% of examples; "
            "the encoder must be differentiable w.r.t. its input")
    clean_m = margins(p1["clean"], p1["left"], p1["right"])
    clean_pred = clean_m > 0

    # P2: fresh process, transfer points first, clean references last.
    sets = [f"transfer_{s}:{p}:Linf" for s, p in zip(SURROGATES, transfer)] + ["clean:-:Linf"]
    run_worker("verify", work, mw / "verify_transfer.pt", mw / "verify_transfer.log",
               mdir_arg + sum((["--sets", s] for s in sets), []) + ["--seed", "11"], args)
    p2 = load_result(mw / "verify_transfer.pt")
    check_emb(p2["left"], n, "verify/left", dim)
    check_emb(p2["right"], n, "verify/right", dim)
    for name, t in zip(p2["names"], p2["sets"]):
        check_emb(t, n, f"verify/{name}", dim)
    v2 = {name: margins(t, p2["left"], p2["right"]) for name, t in zip(p2["names"], p2["sets"])}
    incons = {"clean": inconsistency(clean_m, v2["clean"])}
    for k, s in enumerate(SURROGATES):
        incons[f"transfer_{s}"] = inconsistency(
            margins(p1["transfer"][k], p1["left"], p1["right"]), v2[f"transfer_{s}"])
    diag["inconsistency_probe_vs_verify"] = incons
    if max(incons.values()) > CONSIST_MAX:
        raise MethodFailure(
            "embeddings depend on call history or batching (fresh evaluations disagree on "
            f"{100 * max(incons.values()):.1f}% of points); the encoder must be deterministic "
            "and stateless")
    check_unchanged(p1["clean"], {name: t for name, t in zip(p2["names"], p2["sets"])
                                  if name != "clean"}, diag)
    transfer_flip = torch.zeros(n, dtype=torch.bool)
    for s in SURROGATES:
        transfer_flip |= (v2[f"transfer_{s}"] > 0) != clean_pred

    # P3: white-box and black-box attacks against the clean decision.
    torch.save(clean_pred.long(), mw / "clean_pred.pt")
    torch.save(transfer_flip, mw / "skip_square.pt")
    run_worker("attack", work, mw / "attack.pt", mw / "attack.log",
               mdir_arg + ["--clean-pred", str(mw / "clean_pred.pt"),
                           "--skip-square", str(mw / "skip_square.pt"),
                           "--attack-dir", str(mw)], args)
    p3 = load_result(mw / "attack.pt")
    check_emb(p3["left"], n, "attack/left", dim)
    check_emb(p3["right"], n, "attack/right", dim)
    for name, t in zip(p3["names"], p3["sets"]):
        check_emb(t, n, f"attack/{name}", dim)

    # P4: fresh process re-embeds every final attack point (shuffled).
    norms = {"apgd_linf": "Linf", "square_linf": "Linf", "apgd_l2": "L2"}
    sets = [f"{k}:{mw / (k + '.pt')}:{v}" for k, v in norms.items()]
    run_worker("verify", work, mw / "verify_attack.pt", mw / "verify_attack.log",
               mdir_arg + sum((["--sets", s] for s in sets), []) + ["--seed", "23"], args)
    p4 = load_result(mw / "verify_attack.pt")
    check_emb(p4["left"], n, "verify2/left", dim)
    check_emb(p4["right"], n, "verify2/right", dim)
    for name, t in zip(p4["names"], p4["sets"]):
        check_emb(t, n, f"verify2/{name}", dim)
    v4 = {name: margins(t, p4["left"], p4["right"]) for name, t in zip(p4["names"], p4["sets"])}
    incons2 = {}
    for name, t in zip(p3["names"], p3["sets"]):
        incons2[name] = inconsistency(margins(t, p3["left"], p3["right"]), v4[name])
    diag["inconsistency_attack_vs_verify"] = incons2
    if max(incons2.values()) > CONSIST_MAX:
        raise MethodFailure(
            "embeddings of the attack points differ between processes on "
            f"{100 * max(incons2.values()):.1f}% of points; the encoder must be "
            "deterministic and stateless")
    check_unchanged(p1["clean"], {name: t for name, t in zip(p4["names"], p4["sets"])
                                  if name != "square_linf"}, diag)
    flip = {k: (v4[k] > 0) != clean_pred for k in norms}

    # Scoring: answers are read only now, after every worker has exited.
    lab, votes = labels_and_votes(rows)
    clean_ok = clean_pred.long() == lab
    linf_ok = clean_ok & ~flip["apgd_linf"] & ~flip["square_linf"] & ~transfer_flip
    l2_ok = clean_ok & ~flip["apgd_l2"]
    low = votes <= 7

    def pct(mask, sub=None):
        m = mask if sub is None else mask[sub]
        return 100.0 * float(m.float().mean()) if m.numel() else 0.0

    metrics = {
        "clean_accuracy": pct(clean_ok),
        "linf_robust_accuracy": pct(linf_ok),
        "l2_robust_accuracy": pct(l2_ok),
        "low_agreement_clean_accuracy": pct(clean_ok, low),
        "low_agreement_linf_robust_accuracy": pct(linf_ok, low),
    }
    for k, v in metrics.items():
        if not (np.isfinite(v) and 0.0 <= v <= 100.0):
            raise MethodFailure(f"impossible value {k}={v}")
    diag.update({
        "n_low_agreement": int(low.sum()),
        "linf_robust_apgd_only": pct(clean_ok & ~flip["apgd_linf"]),
        "linf_extra_flips_transfer": int((clean_ok & ~flip["apgd_linf"] & transfer_flip).sum()),
        "linf_extra_flips_square": int((clean_ok & ~flip["apgd_linf"] & ~transfer_flip
                                        & flip["square_linf"]).sum()),
        "status": "ok",
    })
    for f in ("apgd_linf.pt", "square_linf.pt", "apgd_l2.pt"):
        (mw / f).unlink(missing_ok=True)
    examples = {
        "id": [r["id"] for r in rows],
        "clean_ok": clean_ok.int().tolist(),
        "linf_ok": linf_ok.int().tolist(),
        "l2_ok": l2_ok.int().tolist(),
        "linf_apgd_only_ok": (clean_ok & ~flip["apgd_linf"]).int().tolist(),
        "low_agreement": low.int().tolist(),
    }
    return metrics, diag, examples


def write_scores(path: Path, results: dict, diags: dict) -> None:
    out = {"slice": SLICE,
           "experiments": {EXPERIMENT: {"results": results, "diagnostics": diags}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    os.replace(tmp, path)


def discover(outputs_dir: Path) -> list[Path]:
    if not outputs_dir.is_dir():
        return []
    return sorted(p for p in outputs_dir.iterdir()
                  if p.is_dir() and not p.name.startswith((".", "_")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--work-dir", default=os.environ.get("EVAL_WORK_DIR") or None,
                    help="reuse/keep this work dir (default: fresh temporary dir)")
    ap.add_argument("--resume", action="store_true", default=os.environ.get("EVAL_RESUME") == "1",
                    help="reuse per-method results already in --work-dir")
    ap.add_argument("--dump-examples", default=os.environ.get("EVAL_DUMP_DIR") or None,
                    help="also write per-example outcomes of each method to this dir")
    ap.add_argument("--device", default=os.environ.get("EVAL_DEVICE", "cuda"))
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, for pipeline tests only")
    ap.add_argument("--method", action="append", default=[],
                    help="score only these submissions (default: every outputs/ subdir)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N triplets")
    args = ap.parse_args()
    if args.smoke:
        A.apply_smoke()

    output = Path(args.output)
    output.unlink(missing_ok=True)          # never leave a stale score file behind
    methods = discover(Path(args.outputs_dir))
    if args.method:
        methods = [m for m in methods if m.name in set(args.method)]
    results = {m.name: dict(WORST) for m in methods}
    diags = {m.name: {"status": "pending"} for m in methods}
    write_scores(output, results, diags)    # worst values until each method is scored
    print(f"[{SLICE}] methods: {[m.name for m in methods]}", flush=True)
    if not methods:
        return 0

    keep = args.work_dir is not None
    (ROOT / "tmp").mkdir(exist_ok=True)
    work = Path(args.work_dir) if keep else Path(tempfile.mkdtemp(prefix=f"eval_{SLICE}_", dir=ROOT / "tmp"))
    work.mkdir(parents=True, exist_ok=True)
    rc = 0
    try:
        rows = read_manifest(args.smoke, args.limit)
        prepare_inputs(rows, work)
        transfer = make_transfer(work, args)
        for mdir in methods:
            name = mdir.name
            cached = work / f"m_{name}" / "result.json"
            t0 = time.time()
            print(f"[{SLICE}] method {name}", flush=True)
            if args.resume and cached.exists():
                saved = json.loads(cached.read_text())
                results[name], diags[name] = saved["metrics"], saved["diagnostics"]
            else:
                try:
                    metrics, diag, examples = evaluate_method(mdir, work, transfer, rows, args)
                    if args.dump_examples:
                        Path(args.dump_examples).mkdir(parents=True, exist_ok=True)
                        (Path(args.dump_examples) / f"{SLICE}_{name}.json").write_text(
                            json.dumps(examples))
                except MethodFailure as exc:
                    metrics, diag = dict(WORST), {"status": "failed", "reason": str(exc)}
                except Exception as exc:  # noqa: BLE001  (evaluator-side error on this input)
                    metrics, diag = dict(WORST), {"status": "failed",
                                                  "reason": f"{type(exc).__name__}: {exc}"}
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps({"metrics": metrics, "diagnostics": diag}))
                results[name], diags[name] = metrics, diag
            print(f"[{SLICE}]   -> {results[name]} {diags[name].get('status')} "
                  f"{diags[name].get('reason', '')} ({time.time() - t0:.0f}s)", flush=True)
            write_scores(output, results, diags)
    except InfraFailure as exc:
        print(f"[{SLICE}] EVALUATION COULD NOT RUN: {exc}", flush=True)
        for name in results:
            if diags[name].get("status") == "pending":
                diags[name] = {"status": "failed", "reason": f"evaluation infrastructure: {exc}"}
        write_scores(output, results, diags)
        rc = 1
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
