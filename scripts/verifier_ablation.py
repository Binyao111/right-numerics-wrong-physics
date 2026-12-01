"""E5: verifier ablation on the stored calibration runs (no new solves).

Every acceptance rule is applied to the same 2000 runs of five correct implementations and the same
1857 runs of seven mutants whose bug changes the discrete problem (definition as in calibrate_verifier.py).
False rejection = correct runs rejected; false acceptance = material mutant runs accepted.

Usage: python scripts/verifier_ablation.py --out results/verifier_ablation
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict

SETS = ("calibration", "calibration_heldout", "calibration_heldout2")
MUTANTS = ("arith", "facek", "dir_center", "dir_full", "flux_sign", "src_sign", "node_grid")
SLACK, CLOSE, FLOOR, ORDER_TOL = 10.0, 1.5, 1e-4, 0.15


def bug_matters(fam: dict, style: str) -> bool:
    """Structural relevance from the stored family labels (reproduces calibrate_verifier.bug_matters)."""
    if style in ("arith", "facek"):
        return fam["k"] in ("layered", "inclusion")
    if style == "flux_sign":
        return fam["bc"] == "mixed_flux"
    if style == "src_sign":
        return fam["src"] != "none"
    return True


def output_differs(r, ref, rtol=0.05) -> bool:
    if not r["exec_ok"]:
        return True
    return any(abs(r[k] - ref[k]) > rtol * max(ref[k], 1e-14) for k in ("err_var", "err_var_coarse"))


def load(root: str):
    rows = []
    for s in SETS:
        with open(os.path.join(root, s, "runs.jsonl")) as fh:
            for line in fh:
                r = json.loads(line)
                r["set"] = s
                rows.append(r)
    vec = {(r["set"], r["pid"]): r for r in rows if r["style"] == "vector"}
    correct = [r for r in rows if r["style"] not in MUTANTS]
    mutant = [r for r in rows if r["style"] in MUTANTS and bug_matters(r["family"], r["style"])
              and output_differs(r, vec[(r["set"], r["pid"])])]
    return correct, mutant


def fin(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def scale(r) -> float:
    return max(r["ref_err"], r["alt_err"])


def order_ok(r) -> bool:
    return fin(r.get("order")) and fin(r.get("ref_order")) and r["order"] >= r["ref_order"] - ORDER_TOL


def rules(thr: dict):
    """name -> (family, predicate). Reference-scaled rules use the per-problem error s_k of correct schemes."""
    ex = lambda r: bool(r["exec_ok"])
    e2 = lambda r: r["err_var"]
    R = {
        "Execution only": ("execution", ex),
        "Fixed tolerance, e_64 <= 1e-2": ("fixed", lambda r: ex(r) and e2(r) <= 1e-2),
        "Fixed tolerance, e_64 <= 1e-3": ("fixed", lambda r: ex(r) and e2(r) <= 1e-3),
        "Single grid, e_64 <= 10 s_64": ("single", lambda r: ex(r) and e2(r) <= max(SLACK * scale(r), FLOOR)),
        "Single grid, e_64 <= 1.5 s_64": ("single", lambda r: ex(r) and e2(r) <= max(CLOSE * scale(r), FLOOR)),
        "Two grids, e_k <= 10 s_k": ("two", lambda r: ex(r) and bool(r["ok_magnitude"])),
        "Convergence order only": ("order", lambda r: ex(r) and order_ok(r)),
        "Two grids + convergence (ours)": ("ours", lambda r: ex(r) and bool(r["numerical_pass"])),
    }
    for k, lab in (("residual_rel", "Reference-operator residual"), ("bc_violation", "Boundary residual"),
                   ("mass_balance_err", "Global mass balance")):
        R[f"{lab} (threshold = max over correct)"] = (
            "physics", lambda r, k=k: ex(r) and fin(r.get(k)) and r[k] <= thr[k])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/verifier_ablation")
    a = ap.parse_args()
    correct, mutant = load(a.root)
    thr = {k: max(r[k] for r in correct if fin(r.get(k)))
           for k in ("residual_rel", "bc_violation", "mass_balance_err")}
    table, by_bug, rej_by_style = [], {}, {}
    for name, (fam, pred) in rules(thr).items():
        fr = sum(not pred(r) for r in correct)
        fa = sum(pred(r) for r in mutant)
        table.append(dict(rule=name, family=fam, n_correct=len(correct), false_reject=fr,
                          fr_rate=fr / len(correct), n_mutant=len(mutant), false_accept=fa, fa_rate=fa / len(mutant)))
        acc = defaultdict(int)
        for r in mutant:
            acc[r["style"]] += pred(r)
        by_bug[name] = dict(acc)
        rej_by_style[name] = dict(Counter(r["style"] for r in correct if not pred(r)))
    n_bug = dict(Counter(r["style"] for r in mutant))
    # mutants that pass both-grid magnitude but fail only the accuracy-or-order clause
    only_order = [r for r in mutant if r["exec_ok"] and r["ok_magnitude"] and not r["numerical_pass"]]
    extra = dict(n_by_bug=n_bug, thresholds=thr,
                 caught_only_by_convergence_clause=len(only_order),
                 caught_only_by_convergence_clause_by_bug=dict(Counter(r["style"] for r in only_order)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table.json"), "w") as fh:
        json.dump(dict(table=table, accepted_by_bug=by_bug, rejected_correct_by_style=rej_by_style, **extra), fh,
                  indent=1)
    w = max(len(t["rule"]) for t in table)
    print(f"{'rule':{w}s}  {'FR':>11s}  {'FA':>11s}")
    for t in table:
        print(f"{t['rule']:{w}s}  {t['false_reject']:4d} ({100 * t['fr_rate']:4.1f}%)  "
              f"{t['false_accept']:4d} ({100 * t['fa_rate']:4.1f}%)")
    print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
