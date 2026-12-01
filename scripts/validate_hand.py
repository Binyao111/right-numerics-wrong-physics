"""Validate the hand-written test set: every correct reference implementation must pass every problem, and report
the salience effects of each stated ingredient (families outside the generator are reported, not filtered).

    python scripts/validate_hand.py data/problems/test_hand.jsonl --out results/hand_validation.json
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

from physllm.dataset.reference_codes import ALT_STYLES, CORRECT_STYLES, render
from physllm.dataset.salience import salient
from physllm.evaluation.evaluate import load_problems
from physllm.evaluation.verify import get_truth, verify

STYLES = CORRECT_STYLES + ALT_STYLES


def _truth(args):
    p, cache = args
    get_truth(p, cache)
    return p.pid


def _run(args):
    p, style, cache = args
    r = verify(p, get_truth(p, cache), code=render(p, style), timeout=300)
    return dict(pid=p.pid, style=style, passed=bool(r.get("numerical_pass")), status=r.get("status"), err=r.get("error"))


def _sal(p):
    try:
        ok, e = salient(p)
        return p.pid, dict(ok=bool(ok), effects={k: float(v) for k, v in e.items()})
    except Exception as exc:  # families outside the generator may not be supported by the salience probes
        return p.pid, dict(ok=None, error=repr(exc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problems")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    probs = list(load_problems([a.problems]).values())
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(_truth, [(p, a.cache) for p in probs]))
        runs = list(pool.imap_unordered(_run, [(p, s, a.cache) for p in probs for s in STYLES]))
        sal = dict(pool.imap_unordered(_sal, probs))
    by_style = {s: sum(r["passed"] for r in runs if r["style"] == s) for s in STYLES}
    out = dict(n=len(probs), styles=list(STYLES), pass_by_style=by_style,
               failures=[r for r in runs if not r["passed"]], salience=sal)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(dict(n=out["n"], pass_by_style=by_style, n_fail=len(out["failures"]),
                          salience_not_ok=[k for k, v in sal.items() if v.get("ok") is not True]), indent=1))


if __name__ == "__main__":
    main()
