"""Source-sign transition matrix on the PSGB sign category, read directly from BOTH outputs of every pair.

The predicted source of an output is its JSON specification (spec runs) or the specification implied by the solver
header (code runs, physllm.dataset.spec.header_spec); its sign is the sign of the domain-mean source. Cheap (no PDE
solve). Writes one JSON with per-run counts.

    python scripts/sign_transition.py --runs $ROOT/runs/psgb_* $ROOT/api/*_psgb --out results/sign_transition.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from physllm.dataset.spec import header_spec, parse_spec
from physllm.evaluation.extract import extract_code
from physllm.pde.problem import Problem, eval_expr


def mean_sign(f, Lx, Ly) -> int:
    x, y = np.meshgrid(np.linspace(0, Lx, 129), np.linspace(0, Ly, 129), indexing="ij")
    v = float(np.mean(np.broadcast_to(eval_expr(str(f), x, y), x.shape)))
    return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)


def predicted(row, fmt, p) -> int | None:
    try:
        if fmt == "spec":
            spec, _ = parse_spec(row.get("text"))
        else:
            code = extract_code(row.get("text") or "")
            spec = header_spec(code) if code else None
        return None if spec is None else mean_sign(spec["f"], p.Lx, p.Ly)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--psgb", default="data/problems/psgb.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="data/problems/train.jsonl", help="report the source signs of training problems")
    a = ap.parse_args()
    out = {}
    if a.train and os.path.exists(a.train):
        c = Counter()
        with open(a.train) as fh:
            for l in fh:
                p = Problem.from_dict({k: v for k, v in json.loads(l).items()
                                       if k not in ("prompt", "split", "dataset_version")})
                c[mean_sign(p.f, p.Lx, p.Ly)] += 1
        out["_train_source_sign"] = {str(k): v for k, v in sorted(c.items())}
        print("train", out["_train_source_sign"])
    probs = {}
    with open(a.psgb) as fh:
        for l in fh:
            r = json.loads(l)
            if r["desc"]["psgb"]["cat"] == "sign":
                probs[r["pid"]] = (Problem.from_dict({k: v for k, v in r.items()
                                                      if k not in ("prompt", "split", "dataset_version")}),
                                   r["desc"]["psgb"])
    gold = {pid: mean_sign(p.f, p.Lx, p.Ly) for pid, (p, _) in probs.items()}
    for d in a.runs:
        g = os.path.join(d, "gens.jsonl")
        if not os.path.exists(g):
            continue
        name = os.path.basename(d.rstrip("/"))
        fmt = "spec" if re.search(r"sft_spec_s\d|spec_fewshot|spec_zeroshot|^[a-z]+_spec\d_", name) else "code"
        pred = defaultdict(dict)
        with open(g) as fh:
            for l in fh:
                r = json.loads(l)
                if r["pid"] in probs and r.get("decoding", "greedy") == "greedy":
                    p, meta = probs[r["pid"]]
                    pred[meta["base"]][meta["variant"]] = (predicted(r, fmt, p), gold[r["pid"]])
        res = {}
        for second, label in (("c", "cf"), ("i", "inv")):
            c = Counter()
            for base, v in pred.items():
                if "o" not in v or second not in v:
                    continue
                (po, go), (ps, gs) = v["o"], v[second]
                if po is None or ps is None:
                    c["unparsed"] += 1
                    continue
                c[f"gold={go:+d}/{gs:+d} pred={po:+d}/{ps:+d}"] += 1
                c["n"] += 1
                c["same_pred_sign"] += po == ps
                c["both_correct"] += po == go and ps == gs
                c["o_correct"] += po == go
                c["second_correct"] += ps == gs
            res[label] = dict(c)
        out[name] = res
        print(name, json.dumps(res["cf"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
