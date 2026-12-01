"""Truth-free self-check feedback for one repair round of API generations (executes model code).

Uses the same check as physllm.inference.repair: execution errors, shape/finiteness, and a three-grid
self-convergence order test. No reference solution is used.

    python scripts/self_check_feedback.py --problems data/problems/test_id.jsonl data/problems/test_ood.jsonl \
        --gens results/api/haiku_code2/gens.jsonl --round 0 --out results/api/haiku_code2/feedback_round0.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

from physllm.inference import repair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--gens", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-order", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    dec = "greedy" if a.round == 0 else f"round{a.round}"
    with open(a.gens) as fh:
        rows = {g["pid"]: g["text"] for g in map(json.loads, fh) if g["decoding"] == dec}
    pids = sorted(rows)
    with Pool(a.workers, initializer=repair._init, initargs=(a.problems, a.min_order)) as pool:
        checks = pool.map(repair.self_check, [(p, rows[p]) for p in pids], chunksize=1)
    with open(a.out, "w") as fh:
        for p, c in zip(pids, checks):
            fh.write(json.dumps({"pid": p, **c}) + "\n")
    print(f"{dec}: {sum(c['ok'] for c in checks)}/{len(checks)} accepted by self-check")


if __name__ == "__main__":
    main()
