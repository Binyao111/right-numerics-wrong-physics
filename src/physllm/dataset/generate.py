"""Generate the versioned problem sets.

    python -m physllm.dataset.generate --out data/problems --n-train 2000 --n-val 150 --n-test-id 200 --n-test-ood 200

Each split is sampled with its own seed stream; test_ood contains only held-out family combinations
(see families.is_ood), the other splits never contain them. Problems are de-duplicated across
splits by the hash of their mathematical content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np

from ..pde.problem import eval_expr
from .families import is_ood, sample_family, sample_problem
from .prompts import render_problem
from .salience import salient

DATASET_VERSION = "v1"
SPLIT_SEEDS = {"train": 1000, "val": 2000, "test_id": 3000, "test_ood": 4000}
MAX_REDRAWS = 40


def _sane(p) -> bool:
    """Reject degenerate problems (non-positive K, trivial heads)."""
    X, Y = p.cell_centers(*p.base_grid)
    for e in (p.kx, p.ky):
        if np.min(eval_expr(e, X, Y)) <= 0:
            return False
    if p.exact is not None:
        h = eval_expr(p.exact, X, Y)
        if np.std(h) < 1e-3 * (np.abs(h).mean() + 1e-12):
            return False
    return True


def make_split(name: str, n: int, seen: set, stats: Counter) -> list[dict]:
    """Draw a family, then redraw that family's parameters until the problem is sane and salient
    (keeps the family mix intact while removing problems in which a stated ingredient is negligible)."""
    rng = np.random.default_rng(SPLIT_SEEDS[name])
    out = []
    while len(out) < n:
        fam = sample_family(rng)
        if is_ood(fam) != (name == "test_ood"):
            continue
        for _ in range(MAX_REDRAWS):
            seed = int(rng.integers(2**31))
            p = sample_problem(np.random.default_rng(seed), f"{name}-{len(out):05d}", seed, fam)
            key = p.physics_key()
            stats["drawn"] += 1
            if key in seen or not _sane(p):
                stats["insane_or_dup"] += 1
                continue
            ok, _ = salient(p)
            if ok:
                break
            stats["not_salient"] += 1
        else:
            stats["family_given_up"] += 1
            continue
        seen.add(key)
        d = p.to_dict()
        d["split"] = name
        d["prompt"] = render_problem(p)
        d["dataset_version"] = DATASET_VERSION
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/problems")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-test-id", type=int, default=200)
    ap.add_argument("--n-test-ood", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seen: set = set()
    manifest = {"version": DATASET_VERSION, "splits": {}}
    # test splits first so that train can never collide with them
    for name, n in [("test_id", a.n_test_id), ("test_ood", a.n_test_ood), ("val", a.n_val), ("train", a.n_train)]:
        stats: Counter = Counter()
        rows = make_split(name, n, seen, stats)
        path = os.path.join(a.out, f"{name}.jsonl")
        with open(path, "w", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        fams = Counter("/".join([r["family"][k] for k in ("mode", "k", "src", "bc", "dom")]) for r in rows)
        manifest["splits"][name] = {
            "n": len(rows),
            "sha1": hashlib.sha1(open(path, "rb").read()).hexdigest(),
            "seed": SPLIT_SEEDS[name],
            "by_axis": {ax: dict(Counter(r["family"][ax] for r in rows)) for ax in ("mode", "k", "src", "bc", "dom")},
            "n_family_combos": len(fams),
            "generation_stats": dict(stats),
        }
        print(name, len(rows), manifest["splits"][name]["by_axis"])
    with open(os.path.join(a.out, "manifest.json"), "w", newline="\n") as fh:
        json.dump(manifest, fh, indent=1)


if __name__ == "__main__":
    main()
