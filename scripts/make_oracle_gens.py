"""Generation file whose answers are the gold JSON specifications (oracle-specification upper bound).

    python scripts/make_oracle_gens.py --problems data/problems/test_id.jsonl ... --out $ROOT/runs/oracle_spec/gens.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from physllm.dataset.spec import spec_json
from physllm.evaluation.evaluate import load_problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = load_problems(a.problems)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        for pid, p in P.items():
            fh.write(json.dumps({"pid": pid, "decoding": "greedy", "sample": 0, "model": "oracle_spec", "format": "spec",
                                 "text": "```json\n" + spec_json(p) + "\n```", "n_tokens": 0,
                                 "finish_reason": "stop"}) + "\n")
    print("wrote", a.out, len(P))


if __name__ == "__main__":
    main()
