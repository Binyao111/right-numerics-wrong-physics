"""Counterfactual- and paraphrase-augmented SFT sets (training intervention for PSGB).

Both sets keep the prog2 recipe size (4000 rows, so the same 250 optimizer steps): the two rows of --n-pairs random
training problems are removed and replaced by --n-pairs minimal-pair items from the PSGB generator, built with a
different seed, disjoint from PSGB, and never using a held-out phrasing template (physllm.dataset.psgb):
  prog2_cfaug.jsonl    original statement o + semantic-CHANGING statement c   (two different problems)
  prog2_paraaug.jsonl  original statement o + semantic-PRESERVING statement i (the same problem)
The o rows are identical in both sets; every pair uses one correct style for both of its rows, and every target
is verified on its own problem. Pairs are kept only if they are valid PSGB items (each gold solver fails on the
other variant), --n-pairs/7 per category. Solves PDEs: run on a multi-core node.

    python scripts/build_cf_sft.py --base data/sft/prog2.jsonl --truth-cache $ROOT/truth --out-dir data/sft
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import build_psgb  # noqa: E402
from physllm.dataset.psgb import CATEGORIES, candidates, heldout_flags, heldout_templates  # noqa: E402
from physllm.dataset.reference_codes import CORRECT_STYLES, render  # noqa: E402
from physllm.evaluation.verify import get_truth, verify  # noqa: E402


def target_ok(args):
    r, style = args
    p = build_psgb.prob(r)
    code = render(p, style)
    res = verify(p, get_truth(p, build_psgb.CACHE), code=code, timeout=300)
    return r["pid"], bool(res["numerical_pass"]), code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--truth-cache", required=True)
    ap.add_argument("--psgb", default="data/problems/psgb.jsonl")
    ap.add_argument("--n-pairs", type=int, default=504)
    ap.add_argument("--n-cand", type=int, default=200)
    ap.add_argument("--cand-seed", type=int, default=31337)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    held = heldout_templates()
    with open(a.psgb) as fh:
        test_prompts = {json.loads(l)["prompt"] for l in fh}
    items, drop = [], Counter()
    for rows in candidates(a.n_cand, a.cand_seed):
        rows = sorted(rows, key=lambda r: "oic".index(r["desc"]["psgb"]["variant"]))
        f = heldout_flags(rows, held)
        if f["cc_unseen"] or f["si_unseen"]:
            drop["heldout_template"] += 1
            continue
        if any(r["prompt"] in test_prompts for r in rows):
            drop["in_psgb"] += 1
            continue
        for r in rows:
            r["pid"] = r["pid"].replace("psgb-", "cfp-", 1)
            r["split"] = "cf_train"
            r["desc"]["psgb"]["base"] = r["desc"]["psgb"]["base"].replace("psgb-", "cfp-", 1)
        items.append(rows)
    per_cat = -(-a.n_pairs // len(CATEGORIES))
    n_seen = Counter()
    items = [rows for rows in items if (n_seen.update([rows[0]["desc"]["psgb"]["cat"]]) or
                                        n_seen[rows[0]["desc"]["psgb"]["cat"]] <= per_cat + 8)]
    with Pool(a.workers, initializer=build_psgb.init, initargs=(a.truth_cache,)) as pool:
        valid = {b: ok for b, ok, _, _ in pool.imap_unordered(build_psgb.check, items, chunksize=1)}
        kept, per = [], Counter()
        for rows in items:
            cat, b = rows[0]["desc"]["psgb"]["cat"], rows[0]["desc"]["psgb"]["base"]
            if not valid[b]:
                drop["invalid_pair"] += 1
            elif per[cat] < per_cat:
                per[cat] += 1
                kept.append(rows)
        rng = random.Random(a.seed)
        styles = {rows[0]["desc"]["psgb"]["base"]: rng.choice(CORRECT_STYLES) for rows in kept}
        jobs = [(r, styles[rows[0]["desc"]["psgb"]["base"]]) for rows in kept for r in rows]
        tgt = {pid: (ok, code) for pid, ok, code in pool.imap_unordered(target_ok, jobs, chunksize=2)}
    bad = [pid for pid, (ok, _) in tgt.items() if not ok]
    if bad:
        raise SystemExit(f"{len(bad)} reference targets fail their own problem: {bad[:5]}")

    with open(a.base) as fh:
        base = [json.loads(l) for l in fh]
    pids = sorted({r["pid"] for r in base})
    removed = set(random.Random(a.seed + 1).sample(pids, len(kept)))
    slots = [i for i, r in enumerate(base) if r["pid"] in removed]
    assert len(slots) == 2 * len(kept), (len(slots), len(kept))
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {"rows": len(base), "pairs": len(kept), "per_category": dict(per), "removed_problems": len(removed),
             "dropped_candidates": dict(drop), "heldout": held}
    for arm, second in (("cfaug", "c"), ("paraaug", "i")):
        new = []
        for rows in kept:
            by = {r["desc"]["psgb"]["variant"]: r for r in rows}
            cat = by["o"]["desc"]["psgb"]["cat"]
            for v in ("o", second):
                r = by[v]
                new.append({"pid": r["pid"], "prompt": r["prompt"], "source": f"{arm}:{cat}:{v}",
                            "response": f"```python\n{tgt[r['pid']][1].strip()}\n```"})
        out = list(base)
        for i, row in zip(slots, new):
            out[i] = row
        path = os.path.join(a.out_dir, f"prog2_{arm}.jsonl")
        with open(path, "w", newline="\n") as fh:
            for row in out:
                fh.write(json.dumps(row) + "\n")
        with open(path + ".stats.json", "w", newline="\n") as fh:
            json.dump(stats, fh, indent=1)
        print(path, len(out), flush=True)
    with open(os.path.join(a.out_dir, "cf_pairs.jsonl"), "w", newline="\n") as fh:
        for rows in kept:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "heldout"}, indent=1))


if __name__ == "__main__":
    main()
