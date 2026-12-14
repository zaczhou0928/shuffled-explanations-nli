"""Run a list of (condition, seed) jobs one after another, skipping finished ones.

Example: python src/run_queue.py --group main --worker 0 --n_workers 2
Several workers can share the GPU; worker i takes every n-th job.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from train import ROOT, run

SEEDS = [0, 1, 2, 3, 4]
MAIN_SETS = ["snli_dev", "snli_test", "snli_hard", "breaking_nli", "hans"]
GROUPS = {
    # proposal conditions first so the core result exists early
    "core": [(c, s, {}) for s in SEEDS for c in ["A", "B", "C", "D"]],
    "shuffle": [(c, s, {}) for s in SEEDS for c in ["Clocal", "Cchunk"]],
    "component": [(c, s, {}) for s in SEEDS for c in ["E", "F"]],
    "lowdata": [(c, s, {"n_train": 999}) for s in SEEDS for c in ["A", "B", "C", "D"]],
    # replication seeds for the key conditions; the hypotheses they test were
    # written down beforehand in results/replication_hypotheses.md
    "replicate": [(c, s, {}) for s in [5, 6, 7, 8, 9] for c in ["A", "B", "C"]],
    # robustness checks on the 6,000-example setting (three seeds each)
    "tokloss": [("B", s, {"loss_mode": "token"}) for s in [0, 1, 2]],
    # same number of optimisation steps as the full-data runs (18 epochs over 999 examples)
    "lowdata_long": [(c, s, {"n_train": 999, "epochs": 18}) for s in [0, 1, 2] for c in ["A", "B", "C"]],
    "baseline": [("A", s, {"hyp_only": True}) for s in [0, 1, 2]]
                + [("zeroshot", 0, {"eval_sets": MAIN_SETS})]
                + [("fewshot", s, {"eval_sets": MAIN_SETS}) for s in [0, 1, 2]],
    # learning rate is chosen on the label-only baseline, so that the choice
    # cannot favour the explanation conditions
    "tune": [("A", 100, {"lr": lr, "eval_sets": ["snli_dev"], "save_adapter": False, "_tune": True})
             for lr in [1e-4, 2e-4, 5e-4]],
}


def job_dir(cond: str, seed: int, kw: dict) -> Path:
    name = cond
    if kw.get("hyp_only"):
        name += "-hyponly"
    if kw.get("loss_mode") == "token":
        name += "-tok"
    if "n_train" in kw:
        name += f"-n{kw['n_train']}"
    if "epochs" in kw:
        name += f"e{kw['epochs']}"
    if kw.get("_tune"):  # tuning runs
        return ROOT / "results" / "tune" / f"{name}_lr{kw['lr']:g}"
    return ROOT / "results" / "runs" / f"{name}_s{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="+", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="override learning rate")
    a = ap.parse_args()
    jobs = [j for g in a.group for j in GROUPS[g]]
    jobs = jobs[a.worker::a.n_workers]
    for cond, seed, kw in jobs:
        kw = dict(kw)
        if a.lr is not None and "lr" not in kw:
            kw["lr"] = a.lr
        out = job_dir(cond, seed, kw)
        if (out / "metrics.json").exists():
            continue
        t = time.time()
        try:
            kw.pop("_tune", None)
            info = run(cond, seed, out, **kw)
            print(f"[done {time.time() - t:6.0f}s] {out.name}: {json.dumps(info['acc'])}", flush=True)
        except Exception:  # keep the queue going, but leave a trace
            print(f"[FAILED] {out.name}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
