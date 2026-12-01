"""Verify one model response / code string against a problem."""
from __future__ import annotations

import os

import numpy as np

from ..pde.problem import Problem
from ..pde.validation import Truth, compute_truth, score
from .extract import extract_code
from .sandbox import run_solver


TRUTH_VERSION = 2


def truth_path(cache_dir: str, p: Problem) -> str:
    return os.path.join(cache_dir, f"{p.pid}_{p.physics_key()}_v{TRUTH_VERSION}.npz")


def get_truth(p: Problem, cache_dir: str | None) -> Truth:
    if cache_dir:
        path = truth_path(cache_dir, p)
        if os.path.exists(path):
            with np.load(path) as z:
                return Truth.from_npz(z)
    tr = compute_truth(p)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, **tr.to_npz_dict())
        os.replace(tmp, path)
    return tr


def verify(p: Problem, tr: Truth, text: str | None = None, code: str | None = None,
           timeout: float = 60.0) -> dict:
    """Return a flat result dict. exec_ok: ran and returned finite arrays of the right shape."""
    if code is None:
        code = extract_code(text or "")
    if code is None:
        return {"status": "no_code", "exec_ok": False, "numerical_pass": False}
    res = run_solver(code, p.grids, timeout=timeout)
    if res["status"] != "ok":
        return {"status": res["status"], "exec_ok": False, "numerical_pass": False,
                "error": res.get("error", "")}
    hs = res["arrays"]
    for h, g in zip(hs, p.grids):
        if h.shape != tuple(g):
            return {"status": "bad_shape", "exec_ok": False, "numerical_pass": False,
                    "error": f"expected {tuple(g)}, got {h.shape}"}
        if not np.all(np.isfinite(h)):
            return {"status": "nonfinite", "exec_ok": False, "numerical_pass": False}
    out = {"status": "ok", "exec_ok": True, "solve_time": float(sum(res["times"]))}
    try:
        out.update(score(p, tr, hs))
    except (ArithmeticError, ValueError) as ex:  # never let one pathological output abort an evaluation
        return {"status": "score_error", "exec_ok": True, "numerical_pass": False, "error": repr(ex)}
    return out
