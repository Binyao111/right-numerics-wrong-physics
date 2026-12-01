"""Salience checks: every physical ingredient stated in a problem must visibly change its solution.

Without this, e.g. a tiny recharge term or a no-flow-like flux makes sign/BC bugs undetectable and
the problem easier than its family label suggests.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..pde.problem import BC, Problem, eval_expr
from ..pde.reference_solver import solve_reference
from ..pde.validation import var_err

MIN_EFFECT = 0.02        # relative change (w.r.t. head variation) when an ingredient is removed
MIN_INTERFACE = 0.005    # harmonic vs arithmetic face averaging for discontinuous K


def effects(p: Problem) -> dict:
    nx, ny = p.base_grid
    h = solve_reference(p, nx, ny)
    X, Y = p.cell_centers(nx, ny)
    G = np.column_stack([np.ones(X.size), X.ravel(), Y.ravel()])
    plane = G @ np.linalg.lstsq(G, h.ravel(), rcond=None)[0]
    out = {"nonlinearity": var_err(plane.reshape(h.shape), h)}

    def eff(q):
        return var_err(solve_reference(q, nx, ny), h)

    if p.f.strip() != "0":
        out["source"] = eff(dataclasses.replace(p, f="0"))
    if any(b.kind == "flux" and b.value.strip() != "0" for b in p.bcs.values()):
        bcs = {s: (BC("flux", "0") if b.kind == "flux" else b) for s, b in p.bcs.items()}
        out["flux_bc"] = eff(dataclasses.replace(p, bcs=bcs))
    k = p.family.get("k")
    if k in ("smooth", "layered", "inclusion"):
        kbar = repr(float(np.mean(eval_expr(p.kx, X, Y))))
        out["heterogeneity"] = eff(dataclasses.replace(p, kx=kbar, ky=kbar))
    if k == "aniso":
        out["anisotropy"] = eff(dataclasses.replace(p, ky=p.kx))
    if k in ("layered", "inclusion"):
        out["interface"] = var_err(solve_reference(p, nx, ny, face_avg="arith"), h)
    return out


def salient(p: Problem) -> tuple[bool, dict]:
    e = effects(p)
    ok = all(v >= (MIN_INTERFACE if name == "interface" else MIN_EFFECT) for name, v in e.items())
    return ok, e
