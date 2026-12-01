"""Score model generations.

Truth precomputation (CPU-heavy, run once per problem set):
    python -m physllm.evaluation.evaluate --problems data/problems/test_id.jsonl --truth-cache $ROOT/truth --truth-only

Evaluation of a generation file (rows: pid, decoding, sample, text):
    python -m physllm.evaluation.evaluate --problems data/problems/test_*.jsonl \
        --generations gens.jsonl --truth-cache $ROOT/truth --out results/base_nothink
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool

from ..pde.problem import Problem
from .metrics import summarize
from .verify import get_truth, verify

_P: dict = {}
_CACHE: str | None = None
_TIMEOUT = 60.0
_FORMAT: str | None = None
_GROUNDING = False


def load_problems(paths) -> dict:
    probs = {}
    for path in paths:
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                split = d.pop("split", None)
                d.pop("prompt", None)
                d.pop("dataset_version", None)
                d.pop("orig_prompt", None)
                d.pop("para_style", None)
                p = Problem.from_dict(d)
                p.split = split
                probs[p.pid] = p
    return probs


def _init(paths, cache, timeout, fmt=None, grounding=False):
    global _P, _CACHE, _TIMEOUT, _FORMAT, _GROUNDING
    _P, _CACHE, _TIMEOUT, _FORMAT, _GROUNDING = load_problems(paths), cache, timeout, fmt, grounding


def _truth_job(pid):
    t0 = time.time()
    tr = get_truth(_P[pid], _CACHE)
    return pid, time.time() - t0, tr.ref_err, tr.truth_err


def _own_numerics(p, spec, code) -> bool | None:
    """Does the code solve the problem it itself specifies? (None if that problem cannot be set up.)"""
    from ..dataset.spec import spec_to_problem
    try:
        own = spec_to_problem(spec, p, pid=p.pid + "_own")
        res = verify(own, get_truth(own, _CACHE), code=code, timeout=_TIMEOUT)
    except Exception:
        return None
    return bool(res.get("numerical_pass"))


def _eval_job(row):
    from ..dataset.spec import component_accuracy, header_spec, parse_spec, spec_to_code
    from .extract import extract_code
    p = _P[row["pid"]]
    tr = get_truth(p, _CACHE)
    fmt = _FORMAT or row.get("format", "code")
    spec, extra = None, {"format": fmt}
    if fmt == "spec":
        spec, err = parse_spec(row.get("text"))
        if spec is None:
            res = {"status": err, "exec_ok": False, "numerical_pass": False}
        else:
            res = verify(p, tr, code=spec_to_code(spec, p), timeout=_TIMEOUT)
    else:
        code = row.get("code") or extract_code(row.get("text") or "")
        res = verify(p, tr, text=row.get("text"), code=code, timeout=_TIMEOUT)
        if code is not None:
            try:
                spec = header_spec(code)
            except Exception:
                spec = None
        extra["header_parsed"] = spec is not None
    if spec is not None:
        acc = component_accuracy(spec, p)
        extra["spec_acc"] = acc
        if _GROUNDING and fmt == "code" and not res.get("numerical_pass") and not acc["all"]:
            extra["own_numerics_ok"] = _own_numerics(p, spec, code)
    keep = {k: row[k] for k in ("pid", "decoding", "sample", "model", "n_tokens", "finish_reason") if k in row}
    keep.update(res)
    keep.update(extra)
    keep["split"] = p.split
    keep["family"] = p.family
    return keep


def spec_summary(rs: list[dict]) -> dict:
    """Specification accuracy (JSON output or solver header) and the grounding/numerics split of failures."""
    from ..dataset.spec import COMPONENTS
    n = len(rs)
    with_spec = [r for r in rs if "spec_acc" in r]
    out = {"spec_rate": len(with_spec) / max(n, 1),
           "spec_all": sum(r["spec_acc"]["all"] for r in with_spec) / max(n, 1),
           "components": {c: sum(r["spec_acc"][c] for r in with_spec) / max(n, 1) for c in COMPONENTS}}
    fails = [r for r in rs if not r["numerical_pass"]]
    cats = defaultdict(int)
    for r in fails:
        if "spec_acc" not in r:
            cats["no_spec"] += 1
        elif r["spec_acc"]["all"]:
            cats["numerics_only"] += 1
        elif "own_numerics_ok" in r:
            cats["grounding_only" if r["own_numerics_ok"] else
                 ("grounding+numerics" if r["own_numerics_ok"] is False else "grounding+unknown")] += 1
        else:
            cats["grounding"] += 1
    out["failures"] = dict(cats)
    toks = [r["n_tokens"] for r in rs if "n_tokens" in r]
    if toks:
        out["mean_tokens"] = float(sum(toks) / len(toks))
    return out


def summarize_all(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], r.get("decoding", "na"))].append(r)
    out = {}
    for (split, dec), rs in sorted(groups.items()):
        s = summarize(rs)
        fam = {}
        for ax in ("mode", "k", "src", "bc", "dom"):
            by = defaultdict(list)
            for r in rs:
                by[r["family"][ax]].append(r)
            fam[ax] = {v: {"n_problems": len({r["pid"] for r in g}),
                           "pass@1": summarize(g).get("pass@1"),
                           "exec_rate": summarize(g)["exec_rate"]} for v, g in sorted(by.items())}
        s["by_family"] = fam
        s["spec"] = spec_summary(rs)
        out[f"{split}/{dec}"] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--generations")
    ap.add_argument("--truth-cache", required=True)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--truth-only", action="store_true")
    ap.add_argument("--resummarize", action="store_true", help="recompute summary.json from existing <out>/results.jsonl")
    ap.add_argument("--format", choices=("code", "spec"), help="override the per-row 'format' field")
    ap.add_argument("--grounding", action="store_true",
                    help="for failed code outputs with a wrong header spec, check the code against its own spec")
    ap.add_argument("--decoding", help="only verify rows with this decoding (e.g. greedy)")
    a = ap.parse_args()

    if a.resummarize:
        with open(os.path.join(a.out, "results.jsonl")) as fh:
            results = [json.loads(l) for l in fh]
        write_summary(results, a.out)
        return

    with Pool(a.workers, initializer=_init,
              initargs=(a.problems, a.truth_cache, a.timeout, a.format, a.grounding)) as pool:
        pids = list(load_problems(a.problems))
        t0 = time.time()
        tinfo = list(pool.imap_unordered(_truth_job, pids, chunksize=1))
        slow = max(t for _, t, _, _ in tinfo)
        print(f"truth ready for {len(tinfo)} problems in {time.time() - t0:.0f}s (slowest {slow:.1f}s)", flush=True)
        if a.truth_only:
            return
        with open(a.generations) as fh:
            rows = [json.loads(l) for l in fh]
        if a.decoding:
            rows = [r for r in rows if r.get("decoding") == a.decoding]
        known = set(pids)
        if any(r["pid"] not in known for r in rows):
            print(f"skipping {sum(r['pid'] not in known for r in rows)} rows whose pid is not in --problems", flush=True)
            rows = [r for r in rows if r["pid"] in known]
        t0 = time.time()
        results = list(pool.imap_unordered(_eval_job, rows, chunksize=4))
        print(f"verified {len(results)} samples in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(a.out, exist_ok=True)
    results.sort(key=lambda r: (r["pid"], r.get("decoding", ""), r.get("sample", 0)))
    with open(os.path.join(a.out, "results.jsonl"), "w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    write_summary(results, a.out)


def write_summary(results, out):
    summary = summarize_all(results)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    for key, s in summary.items():
        if "exec_rate" not in s:
            continue
        print(f"{key}: n={s['n_problems']} exec={s['exec_rate']:.3f} num={s['numerical_success']:.3f} "
              f"pass@1={s.get('pass@1', float('nan')):.3f} pass@5={s.get('pass@5', float('nan')):.3f} "
              f"outcomes={s['outcomes']}")


if __name__ == "__main__":
    main()
