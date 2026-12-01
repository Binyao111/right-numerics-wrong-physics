"""Calibrate the verifier: correct reference implementations must pass, mutants should fail.

Usage: python scripts/calibrate_verifier.py --n 60 --out results/calibration
Writes per-run rows (jsonl) and a summary table (json + printed).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from physllm.dataset.families import sample_family, sample_problem
from physllm.dataset.reference_codes import ALT_STYLES, CORRECT_STYLES, MUTANTS, render
from physllm.evaluation.verify import get_truth, verify

STYLES = CORRECT_STYLES + ALT_STYLES + MUTANTS


def make_problems(n: int, seed: int):
    """Same family mix and salience filter as the dataset generator (OOD families included)."""
    from physllm.dataset.generate import _sane
    from physllm.dataset.salience import salient
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        fam = sample_family(rng)
        for _ in range(40):
            s = int(rng.integers(2**31))
            p = sample_problem(np.random.default_rng(s), f"cal{len(out):04d}", s, fam)
            if _sane(p) and salient(p)[0]:
                out.append(p)
                break
    return out


def run_one(args):
    p, style, cache = args
    t0 = time.time()
    tr = get_truth(p, cache)
    r = verify(p, tr, code=render(p, style), timeout=300)
    r.update(pid=p.pid, style=style, family=p.family, t=time.time() - t0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--cache", default="data/generated/truth_cal")
    ap.add_argument("--resummarize", action="store_true", help="recompute the table from existing runs.jsonl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    probs = make_problems(a.n, a.seed)
    if a.resummarize:
        with open(os.path.join(a.out, "runs.jsonl")) as fh:
            rows = [json.loads(line) for line in fh]
        summarize(rows, probs, a.out)
        return
    with Pool(a.workers) as pool:  # truths first so styles share the cache
        list(pool.imap_unordered(get_truth_task, [(p, a.cache) for p in probs]))
        rows = list(pool.imap_unordered(run_one, [(p, s, a.cache) for p in probs for s in STYLES]))
    with open(os.path.join(a.out, "runs.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=float) + "\n")
    summarize(rows, probs, a.out)


def summarize(rows, probs, out):
    P = {p.pid: p for p in probs}
    vec = {r["pid"]: r for r in rows if r["style"] == "vector"}
    tab = defaultdict(lambda: {"n": 0, "pass": 0, "ok": 0, "relevant": 0, "relevant_pass": 0, "max_ratio": 0.0})
    for r in rows:
        d = tab[r["style"]]
        d["n"] += 1
        d["ok"] += r["exec_ok"]
        d["pass"] += bool(r.get("numerical_pass"))
        if r["style"] in MUTANTS and bug_matters(P[r["pid"]], r["style"]) and output_differs(r, vec[r["pid"]]):
            d["relevant"] += 1
            d["relevant_pass"] += bool(r.get("numerical_pass"))
        if r["style"] not in MUTANTS and r["exec_ok"]:
            d["max_ratio"] = max(d["max_ratio"], r["err_ratio"])
    print(f"{'style':12s} {'n':>4s} {'exec':>5s} {'pass':>5s} {'bug-matters':>12s} {'of-which-pass':>14s} {'max e/r':>8s}")
    for s in STYLES:
        d = tab[s]
        print(f"{s:12s} {d['n']:4d} {d['ok']:5d} {d['pass']:5d} {d['relevant']:12d} {d['relevant_pass']:14d} "
              f"{d['max_ratio']:8.2f}")
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(tab, fh, indent=1)


def bug_matters(p, style: str) -> bool:
    """Structural test whether a mutant's bug changes the discrete problem at all."""
    if style in ("arith", "facek"):
        return p.family["k"] in ("layered", "inclusion")
    if style == "flux_sign":
        return any(b.kind == "flux" and b.value.strip() != "0" for b in p.bcs.values())
    if style == "src_sign":
        return p.f.strip() != "0"
    return True


def output_differs(r, ref, rtol: float = 0.05) -> bool:
    """Empirical relevance: the bug changes the error against the truth by > rtol on either grid
    (identical outputs give identical errors; a < 5% change leaves the answer as accurate as the reference)."""
    if not r["exec_ok"]:
        return True
    return any(abs(r[k] - ref[k]) > rtol * max(ref[k], 1e-14) for k in ("err_var", "err_var_coarse"))


def get_truth_task(args):
    p, cache = args
    get_truth(p, cache)


if __name__ == "__main__":
    main()
