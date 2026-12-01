"""Build an SFT set from verified generations (teacher distillation or rejection sampling).

Joins a generations file (text) with its evaluation results (numerical_pass), keeps passing responses
for *train* problems only, de-duplicates identical code, and caps samples per problem.

    python -m physllm.training.build_sft --problems data/problems/train.jsonl \
        --gens g1.jsonl --results r1/results.jsonl [--gens g2.jsonl --results r2/results.jsonl] \
        --per-problem 2 --out data/sft/distill.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

from ..evaluation.extract import extract_code, strip_thinking


def norm_code(code: str) -> str:
    code = re.sub(r"#.*", "", code)
    return re.sub(r"\s+", "", code)


def clean_response(text: str) -> str:
    """Final answer only (reasoning removed); training targets are non-thinking responses."""
    return strip_thinking(text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True, help="train split jsonl (only these pids are used)")
    ap.add_argument("--gens", nargs="*", default=[])
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--per-problem", type=int, default=2)
    ap.add_argument("--programmatic", type=float, default=0.0,
                    help="fraction of train problems without a verified sample that get a programmatic reference")
    ap.add_argument("--prog-styles", type=int, default=1,
                    help="number of distinct reference styles per programmatic problem")
    ap.add_argument("--limit-problems", type=int, help="use only the first N train problems (data-fraction ablation)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert len(a.gens) == len(a.results)
    rng = random.Random(a.seed)

    with open(a.problems) as fh:
        probs = {d["pid"]: d for d in map(json.loads, fh)}
    assert all(d["split"] == "train" for d in probs.values()), "SFT data must come from the train split only"
    if a.limit_problems:
        probs = dict(list(probs.items())[: a.limit_problems])

    cands = defaultdict(list)
    stats = Counter()
    for gpath, rpath in zip(a.gens, a.results):
        with open(gpath) as fh:
            texts = {(g["pid"], g["decoding"], g["sample"]): g for g in map(json.loads, fh)}
        with open(rpath) as fh:
            for r in map(json.loads, fh):
                if r["pid"] not in probs:
                    continue
                stats["evaluated"] += 1
                if not r.get("numerical_pass"):
                    continue
                g = texts[(r["pid"], r["decoding"], r["sample"])]
                if g.get("finish_reason") != "stop":
                    stats["truncated"] += 1
                    continue
                resp = clean_response(g["text"])
                code = extract_code(resp)
                if not code:
                    continue
                cands[r["pid"]].append({"response": resp, "code_key": hashlib.sha1(norm_code(code).encode()).hexdigest(),
                                        "source": g.get("model", os.path.basename(gpath)),
                                        "err_ratio": r.get("err_ratio")})
                stats["passed"] += 1

    rows = []
    for pid, cs in cands.items():
        rng.shuffle(cs)
        seen, kept = set(), 0
        for c in cs:
            if c["code_key"] in seen:
                stats["dup_code"] += 1
                continue
            seen.add(c["code_key"])
            rows.append({"pid": pid, "prompt": probs[pid]["prompt"], "response": c["response"], "source": c["source"]})
            kept += 1
            if kept >= a.per_problem:
                break

    if a.programmatic > 0:
        from ..dataset.reference_codes import CORRECT_STYLES, render
        from ..evaluation.evaluate import load_problems
        P = load_problems([a.problems])
        missing = [pid for pid in probs if pid not in cands]
        rng.shuffle(missing)
        for pid in missing[: int(round(a.programmatic * len(missing)))]:
            for style in rng.sample(CORRECT_STYLES, min(a.prog_styles, len(CORRECT_STYLES))):
                code = render(P[pid], style)
                rows.append({"pid": pid, "prompt": probs[pid]["prompt"], "source": f"programmatic:{style}",
                             "response": f"```python\n{code.strip()}\n```"})
                stats["programmatic"] += 1

    rng.shuffle(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    stats["problems_covered"] = len({r["pid"] for r in rows})
    stats["rows"] = len(rows)
    stats["train_problems"] = len(probs)
    with open(a.out + ".stats.json", "w", newline="\n") as fh:
        json.dump(dict(stats), fh, indent=1)
    print(dict(stats))


if __name__ == "__main__":
    main()
