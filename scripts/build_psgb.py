"""Build the PSGB test file from generator candidates, keeping only valid minimal pairs.

A candidate item (o, i, c) is kept when
  * the reference solver for P_o passes the verifier on P_o, and the one for P_c passes on P_c (gold is solvable);
  * the reference solver for P_o FAILS on P_c and the one for P_c FAILS on P_o (the edit changes the answer
    beyond the verifier tolerance, so the semantic-changing variant cannot be solved by ignoring the edit).
The first --per-cat valid items of every category are kept (candidate order is fixed by the seed).
Solves PDEs: run on a multi-core node.

    python scripts/build_psgb.py --truth-cache $ROOT/truth --out data/problems/psgb.jsonl --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

from physllm.dataset.psgb import CATEGORIES, candidates
from physllm.dataset.reference_codes import render
from physllm.evaluation.verify import get_truth, verify
from physllm.pde.problem import Problem

CACHE = None


def prob(r: dict) -> Problem:
    return Problem.from_dict({k: v for k, v in r.items() if k not in ("prompt", "split", "dataset_version")})


def check(rows):
    po, pi, pc = (prob(r) for r in rows)
    to, tc = get_truth(po, CACHE), get_truth(pc, CACHE)
    get_truth(pi, CACHE)
    code_o, code_c = render(po, "vector"), render(pc, "vector")
    r = dict(gold_o=verify(po, to, code=code_o, timeout=300), gold_c=verify(pc, tc, code=code_c, timeout=300),
             o_on_c=verify(pc, tc, code=code_o, timeout=300), c_on_o=verify(po, to, code=code_c, timeout=300))
    ok = (r["gold_o"]["numerical_pass"] and r["gold_c"]["numerical_pass"]
          and not r["o_on_c"]["numerical_pass"] and not r["c_on_o"]["numerical_pass"])
    ratio = min(r["o_on_c"].get("err_ratio", float("inf")), r["c_on_o"].get("err_ratio", float("inf")))
    return rows[0]["desc"]["psgb"]["base"], bool(ok), float(ratio), {k: bool(v["numerical_pass"]) for k, v in r.items()}


def init(cache):
    global CACHE
    CACHE = cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cand", type=int, default=64)
    ap.add_argument("--per-cat", type=int, default=50)
    ap.add_argument("--truth-cache", required=True)
    ap.add_argument("--out", default="data/problems/psgb.jsonl")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    items = candidates(a.n_cand)
    with Pool(a.workers, initializer=init, initargs=(a.truth_cache,)) as pool:
        res = {b: (ok, ratio, flags) for b, ok, ratio, flags in pool.imap_unordered(check, items, chunksize=1)}
    kept, stats = [], Counter()
    per = Counter()
    for rows in items:
        b = rows[0]["desc"]["psgb"]["base"]
        cat = rows[0]["desc"]["psgb"]["cat"]
        ok, ratio, flags = res[b]
        stats[(cat, "valid" if ok else "invalid")] += 1
        if not ok:
            for k, v in flags.items():
                stats[(cat, f"{k}={v}")] += 1
        if ok and per[cat] < a.per_cat:
            per[cat] += 1
            for r in rows:
                r["desc"]["psgb"]["cf_err_ratio"] = ratio
            kept.extend(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    # counterfactual pids carrying the ORIGINAL physics: an answer to the -c prompt that passes here ignored the edit
    by_pid = {r["pid"]: r for r in kept}
    with open(a.out.replace(".jsonl", "_swap.jsonl"), "w") as fh:
        for r in kept:
            if r["pid"].endswith("-c"):
                fh.write(json.dumps(dict(by_pid[r["pid"][:-1] + "o"], pid=r["pid"], prompt=r["prompt"])) + "\n")
    summary = {"kept_per_cat": dict(per), "rows": len(kept),
               "candidates": {f"{c}/{k}": v for (c, k), v in sorted(stats.items())}}
    with open(a.out.replace(".jsonl", ".stats.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    short = [c for c in CATEGORIES if per[c] < a.per_cat]
    if short:
        raise SystemExit(f"categories short of {a.per_cat}: {short}")


if __name__ == "__main__":
    main()
