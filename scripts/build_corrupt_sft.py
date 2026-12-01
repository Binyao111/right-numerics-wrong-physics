"""Corrupted-supervision SFT sets: the prog2 recipe (2000 train problems x 2 correct styles = 4000 rows) with a
fraction of the rows replaced by verified-wrong solvers.

Two corruption types, each verified to *run* and to *fail* the numerical verifier on the gold problem:
  num   numerical-discretisation errors: the gold specification rendered with a mutant scheme
        (arithmetic face averaging, wrong face conductivity, Dirichlet value at the cell centre or a full cell
        away, node-centred grid);
  spec  physical-specification errors: the correct scheme (same style as the replaced row) rendered for a wrong
        reading of the problem (source sign, flux sign, swapped opposite boundaries, Dirichlet side read as
        no-flow, conductivity or boundary head mis-scaled).
Levels are nested (the 5% rows are a subset of the 10% rows, ...) so the arms differ only in the corruption.

    python scripts/build_corrupt_sft.py --base data/sft/prog2.jsonl --problems data/problems/train.jsonl \
        --truth-cache $ROOT/truth --levels 5 10 25 50 --out-dir data/sft
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from multiprocessing import Pool

import numpy as np

from physllm.dataset.reference_codes import render
from physllm.evaluation.evaluate import load_problems
from physllm.evaluation.verify import get_truth, verify
from physllm.pde.problem import BC, SIDES, Problem, eval_expr

NUM_MUTANTS = ("arith", "facek", "dir_center", "dir_full", "node_grid")
OPPOSITE = {"left": "right", "right": "left", "bottom": "top", "top": "bottom"}

_P: dict = {}
_CACHE = None
_ONLY = None


def _nonzero(expr: str, p: Problem) -> bool:
    X, Y = p.cell_centers(*p.grids[-1])
    with np.errstate(all="ignore"):
        v = eval_expr(expr, X, Y)
    return bool(np.max(np.abs(v)) > 1e-12)


def _copy(p: Problem, **kw) -> Problem:
    d = dict(Lx=p.Lx, Ly=p.Ly, kx=p.kx, ky=p.ky, f=p.f, bcs=dict(p.bcs))
    d.update(kw)
    return Problem(pid=p.pid, family=dict(p.family), exact=None, base_grid=p.base_grid, desc={}, seed=p.seed, **d)


def spec_corruptions(p: Problem, rng: random.Random) -> list[tuple[str, Problem]]:
    out = []
    if _nonzero(p.f, p):
        out.append(("src_sign", _copy(p, f=f"-({p.f})")))
    for s in SIDES:
        b = p.bcs[s]
        if b.kind == "flux" and _nonzero(b.value, p):
            out.append(("flux_sign", _copy(p, bcs={**p.bcs, s: BC("flux", f"-({b.value})")})))
    s = rng.choice([s for s in ("left", "bottom") if p.bcs[s] != p.bcs[OPPOSITE[s]]] or ["left"])
    o = OPPOSITE[s]
    out.append(("swap_sides", _copy(p, bcs={**p.bcs, s: p.bcs[o], o: p.bcs[s]})))
    dirs = [s for s in SIDES if p.bcs[s].kind == "dirichlet"]
    if len(dirs) >= 2:
        s = rng.choice(dirs)
        out.append(("dirichlet_as_noflow", _copy(p, bcs={**p.bcs, s: BC("flux", "0")})))
    fac = rng.choice((0.1, 10.0))
    out.append(("k_scale", _copy(p, kx=f"{fac}*({p.kx})", ky=f"{fac}*({p.ky})")))
    s = rng.choice(dirs)
    out.append(("head_scale", _copy(p, bcs={**p.bcs, s: BC("dirichlet", f"{rng.choice((0.5, 2.0))}*({p.bcs[s].value})")})))
    rng.shuffle(out)
    return out


def _init(paths, cache, only=None):
    global _P, _CACHE, _ONLY
    _P, _CACHE, _ONLY = load_problems(paths), cache, only


def _job(args):
    """First corruption of the requested type that runs and fails on the gold problem."""
    i, pid, style, kind, seed = args
    p = _P[pid]
    tr = get_truth(p, _CACHE)
    rng = random.Random(seed)
    if kind == "num":
        cands = [(m, render(p, m)) for m in rng.sample(NUM_MUTANTS, len(NUM_MUTANTS))]
    else:
        cands = [(name, render(q, style)) for name, q in spec_corruptions(p, rng)]
    if _ONLY:
        cands = [c for c in cands if c[0] == _ONLY]
    for name, code in cands:
        r = verify(p, tr, code=code)
        if r["exec_ok"] and not r["numerical_pass"]:
            return i, name, code, r.get("err_var")
    return i, None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="prog2 SFT file (programmatic rows, source programmatic:<style>)")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--truth-cache", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[5, 10, 25, 50])
    ap.add_argument("--types", nargs="+", default=["num", "spec"])
    ap.add_argument("--only", help="coherent control: use this single corruption (e.g. dir_center, src_sign); "
                                   "output files get the suffix _<only>")
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.base) as fh:
        base = [json.loads(l) for l in fh]
    n = len(base)
    order = list(range(n))
    random.Random(a.seed).shuffle(order)
    need = order[: int(round(max(a.levels) / 100 * n))]
    # spare rows replace selected rows whose problem admits no failing corruption of the given type
    spare = order[len(need):]
    with Pool(a.workers, initializer=_init, initargs=([a.problems], a.truth_cache, a.only)) as pool:
        for kind in a.types:
            chosen, repl, stats = [], {}, Counter()
            queue = list(need)
            pos = 0
            while len(chosen) < len(need):
                batch = queue[pos:pos + (len(need) - len(chosen))]
                if not batch:
                    batch = spare[:len(need) - len(chosen)]
                    spare = spare[len(batch):]
                    if not batch:
                        break
                else:
                    pos += len(batch)
                jobs = [(i, base[i]["pid"], base[i]["source"].split(":")[-1], kind, a.seed * 100003 + i) for i in batch]
                res = {i: (name, code, err) for i, name, code, err in pool.imap_unordered(_job, jobs, chunksize=2)}
                for i in batch:  # keep the random order so that the levels stay nested
                    name, code, err = res[i]
                    if name is None:
                        stats["no_failing_corruption"] += 1
                        continue
                    chosen.append(i)
                    repl[i] = (name, code, err)
            for lvl in a.levels:
                k = int(round(lvl / 100 * n))
                sel = set(chosen[:k])
                c = Counter()
                path = os.path.join(a.out_dir, f"prog2_corrupt_{kind}{lvl}{'_' + a.only if a.only else ''}.jsonl")
                with open(path, "w", newline="\n") as fh:
                    for i, row in enumerate(base):
                        if i in sel:
                            name, code, _ = repl[i]
                            c[name] += 1
                            row = {"pid": row["pid"], "prompt": row["prompt"], "source": f"corrupt_{kind}:{name}",
                                   "response": f"```python\n{code.strip()}\n```"}
                        fh.write(json.dumps(row) + "\n")
                info = {"rows": n, "corrupted": len(sel), "level": lvl, "type": kind, "by_corruption": dict(c),
                        "median_err_var": float(np.median([repl[i][2] for i in sel])) if sel else None,
                        "skipped": dict(stats)}
                with open(path + ".stats.json", "w", newline="\n") as fh:
                    json.dump(info, fh, indent=1)
                print(path, info, flush=True)


if __name__ == "__main__":
    main()
