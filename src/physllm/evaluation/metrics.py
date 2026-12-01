"""Aggregate metrics with uncertainty estimates."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

TIERS = {
    "exec": lambda r: True,
    "err<0.1": lambda r: r.get("err_var", math.inf) < 0.1,
    "err<0.01": lambda r: r.get("err_var", math.inf) < 0.01,
    "rel_l2<0.01": lambda r: r.get("rel_l2", math.inf) < 0.01,
    "err<0.1&order>=1": lambda r: r.get("err_var", math.inf) < 0.1 and r.get("order", -math.inf) >= 1.0,
    "err<0.1&order>=1.8": lambda r: r.get("err_var", math.inf) < 0.1 and r.get("order", -math.inf) >= 1.8,
    "strict_pass": lambda r: bool(r["numerical_pass"]),
}

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021) for n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def wilson(successes: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def summarize(rows: list[dict], ks=(1, 5)) -> dict:
    """rows: per-sample results with keys pid, numerical_pass, exec_ok, status, err_var, ...

    Problem-level estimates (pass@k averaged over problems) with bootstrap CIs over problems;
    sample-level rates with Wilson CIs.
    """
    by_pid = defaultdict(list)
    for r in rows:
        by_pid[r["pid"]].append(r)
    n_samples = len(rows)
    out = {"n_problems": len(by_pid), "n_samples": n_samples}
    n_exec = sum(r["exec_ok"] for r in rows)
    n_pass = sum(r["numerical_pass"] for r in rows)
    out["exec_rate"] = n_exec / max(n_samples, 1)
    out["exec_rate_ci"] = wilson(n_exec, n_samples)
    out["numerical_success"] = n_pass / max(n_samples, 1)
    out["numerical_success_ci"] = wilson(n_pass, n_samples)
    out["numerical_success_given_exec"] = n_pass / max(n_exec, 1)
    for k in ks:
        vals = []
        for rs in by_pid.values():
            n, c = len(rs), sum(r["numerical_pass"] for r in rs)
            if n >= k:
                vals.append(pass_at_k(n, c, k))
        if vals:
            out[f"pass@{k}"] = float(np.mean(vals))
            out[f"pass@{k}_ci"] = bootstrap_ci(vals)
    # Looser diagnostic tiers on the same outputs (problem-averaged per-sample rates, bootstrap CIs over problems).
    # err_var = ||h - truth|| / ||truth - mean(truth)|| on the finer grid; order = observed order vs truth.
    tiers = {}
    for name, pred in TIERS.items():
        vals = [float(np.mean([bool(r.get("exec_ok")) and pred(r) for r in rs])) for rs in by_pid.values()]
        tiers[name] = {"rate": float(np.mean(vals)), "ci": bootstrap_ci(vals)}
    out["tiers"] = tiers
    errs = [r["err_var"] for r in rows if r["exec_ok"]]
    if errs:
        out["median_err_var_given_exec"] = float(np.median(errs))
        out["median_rel_l2_given_exec"] = float(np.median([r["rel_l2"] for r in rows if r["exec_ok"]]))
    passed = [r for r in rows if r["numerical_pass"]]
    if passed:
        out["median_err_var_given_pass"] = float(np.median([r["err_var"] for r in passed]))
    ex = [r for r in rows if r["exec_ok"]]
    for key in ("residual_rel", "bc_violation", "mass_balance_err"):
        if ex:
            out[f"median_{key}_given_exec"] = float(np.median([r[key] for r in ex]))
    status = defaultdict(int)
    for r in rows:
        label = "pass" if r["numerical_pass"] else ("wrong_answer" if r["exec_ok"] else r["status"])
        status[label] += 1
    out["outcomes"] = dict(status)
    return out
