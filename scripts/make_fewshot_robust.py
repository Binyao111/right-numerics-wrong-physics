"""Build the robust few-shot exemplar files for the code and specification tasks.

Same two train problems as scripts/make_fewshot.py (so only the exemplar answer changes), with
  * code: the vectorised reference solver, whose header broadcasts every coefficient
    (0 * x + 0 * y + (...)), so copying the exemplar cannot produce scalar-shaped K or source arrays;
  * spec: the JSON specification of the same problem.

    python scripts/make_fewshot_robust.py [--verify]
"""
from __future__ import annotations

import argparse
import json

from physllm.dataset.reference_codes import render
from physllm.dataset.spec import spec_json
from physllm.evaluation.evaluate import load_problems

PIDS = ("train-00268", "train-00021")  # the exemplars of data/fewshot.jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/problems/train.jsonl")
    ap.add_argument("--code-out", default="data/fewshot_robust_code.jsonl")
    ap.add_argument("--spec-out", default="data/fewshot_robust_spec.jsonl")
    ap.add_argument("--verify", action="store_true", help="check both exemplars with the verifier (solves PDEs)")
    a = ap.parse_args()
    with open(a.train) as fh:
        rows = {d["pid"]: d for d in map(json.loads, fh)}
    P = load_problems([a.train])
    code_rows, spec_rows = [], []
    for pid in PIDS:
        p = P[pid]
        code = render(p, "vector").strip()
        if a.verify:
            from physllm.dataset.spec import parse_spec, spec_to_code
            from physllm.evaluation.verify import verify
            from physllm.pde.validation import compute_truth
            tr = compute_truth(p)
            assert verify(p, tr, code=code)["numerical_pass"]
            assert verify(p, tr, code=spec_to_code(parse_spec(spec_json(p))[0], p))["numerical_pass"]
        code_rows.append({"pid": pid, "prompt": rows[pid]["prompt"], "response": (
            "Cell-centered two-point flux finite-volume scheme with harmonic averaging of K at faces; Dirichlet "
            "values are imposed at the boundary faces with a half-cell transmissibility and flux conditions enter "
            "the right-hand side directly. Every coefficient function returns an array of the shape of x.\n\n"
            "```python\n" + code + "\n```")})
        spec_rows.append({"pid": pid, "prompt": rows[pid]["prompt"], "response": "```json\n" + spec_json(p) + "\n```"})
    for path, rs in ((a.code_out, code_rows), (a.spec_out, spec_rows)):
        with open(path, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rs)
        print("wrote", path, [r["pid"] for r in rs])


if __name__ == "__main__":
    main()
