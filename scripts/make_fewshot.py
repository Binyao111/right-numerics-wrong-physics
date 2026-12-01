"""Build the few-shot exemplar file (two train problems + verified programmatic solutions).

    python scripts/make_fewshot.py --out data/fewshot.jsonl
"""
from __future__ import annotations

import argparse
import json

from physllm.dataset.reference_codes import render
from physllm.evaluation.evaluate import load_problems
from physllm.evaluation.verify import verify
from physllm.pde.validation import compute_truth

WANT = [
    {"mode": "reference", "k": "layered", "src": "wells", "bc": "mixed_flux"},
    {"mode": "mms", "k": "smooth", "dom": "rect", "bc": "mixed_flux"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/problems/train.jsonl")
    ap.add_argument("--out", default="data/fewshot.jsonl")
    a = ap.parse_args()
    with open(a.train) as fh:
        rows = {d["pid"]: d for d in map(json.loads, fh)}
    P = load_problems([a.train])
    shots = []
    for want in WANT:
        pid = next(pid for pid, d in rows.items() if all(d["family"][k] == v for k, v in want.items()))
        p = P[pid]
        code = render(p, "ghost").strip()
        r = verify(p, compute_truth(p), code=code)
        assert r["numerical_pass"], r
        resp = ("Cell-centered two-point flux finite-volume scheme with harmonic averaging of K at faces; "
                "Dirichlet values are imposed at the boundary faces through a mirrored ghost cell and "
                "flux conditions enter the right-hand side directly.\n\n```python\n" + code + "\n```")
        shots.append({"pid": pid, "prompt": rows[pid]["prompt"], "response": resp})
        print(pid, p.family, "err_ratio", round(r["err_ratio"], 3))
    with open(a.out, "w") as fh:
        for s in shots:
            fh.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
