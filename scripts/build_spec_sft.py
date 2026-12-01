"""Structured-parsing SFT set: the train problems of the prog2 recipe with JSON-specification targets.

    python scripts/build_spec_sft.py --problems data/problems/train.jsonl --out data/sft/spec.jsonl
Train it for 2 epochs (= 250 optimizer steps at effective batch 16, the same as prog2's 4000 rows x 1 epoch).
"""
from __future__ import annotations

import argparse
import json
import random

from physllm.dataset.spec import spec_json
from physllm.evaluation.evaluate import load_problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="data/problems/train.jsonl")
    ap.add_argument("--out", default="data/sft/spec.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.problems) as fh:
        rows = {d["pid"]: d for d in map(json.loads, fh)}
    assert all(d["split"] == "train" for d in rows.values())
    P = load_problems([a.problems])
    out = [{"pid": pid, "prompt": rows[pid]["prompt"], "source": "spec",
            "response": "```json\n" + spec_json(P[pid]) + "\n```"} for pid in rows]
    random.Random(a.seed).shuffle(out)
    with open(a.out, "w", newline="\n") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print("wrote", a.out, len(out))


if __name__ == "__main__":
    main()
