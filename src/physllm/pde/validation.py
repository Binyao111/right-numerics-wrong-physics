"""Numerical and physics-based scoring of a candidate solution.

Pass criterion (numerical success), evaluated on two grids N1 = base_grid and N2 = 2 * N1:
  e_k   = ||h_k - T_k||_2 / ||T_k - mean(T_k)||_2        (error relative to the head variation)
  r_k   = same metric for the trusted reference FV solver (its own O(h^2) discretisation error)
  a_k   = same metric for a second legitimate scheme (reference solved on a 2x grid, 2x2-block averaged);
          guards against problems where the reference is unusually (super-)accurate
  s_k   = max(r_k, a_k)                                 (scale of the discretisation error of correct schemes)
  p, p_ref = observed orders log2(e_1/e_2), log2(r_1/r_2)
  pass  = e_k <= max(SLACK * s_k, FLOOR) for k = 1, 2                     (no gross error)
          and (e_2 <= max(CLOSE * s_2, FLOOR)                             (as accurate as the reference)
               or p >= p_ref - ORDER_TOL)                                 (or converges like it)
The truth T is the manufactured solution when available, otherwise a Richardson-extrapolated
fine-grid reference, so any consistent second-order scheme passes, not only one specific
implementation. Inconsistent schemes (wrong interface averaging, misplaced Dirichlet data, node/cell
mix-ups) lose an order of convergence and fail unless their error is no larger than the reference's.

Calibration (scripts/calibrate_verifier.py, 400 random problems over 3 seeds; results/calibration*/):
correct implementations (5 styles, 2 numerically distinct) reach e/s <= 4.75 and, whenever e/s > 1.5,
an order deficit <= 0.10; mutants whose bug matters and that are not already 10x off show an order
deficit >= 0.17.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .problem import Problem, eval_expr
from .reference_solver import _side_geometry, assemble, solve_reference, truth

SLACK = 10.0
CLOSE = 1.5
FLOOR = 1e-4
ORDER_TOL = 0.15


def var_err(h: np.ndarray, t: np.ndarray) -> float:
    return float(np.linalg.norm(h - t) / (np.linalg.norm(t - t.mean()) + 1e-300))


def rel_l2(h: np.ndarray, t: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(h - t) / (np.linalg.norm(t) + eps))


@dataclass
class Truth:
    grids: list
    t: list            # trusted solutions on each grid
    ref_err: list      # error of the reference FV solver on each grid (var-normalised)
    truth_err: list    # estimated error of the truth itself
    alt_err: list      # error of the alternative correct scheme (2x grid, block averaged)

    @property
    def ref_order(self) -> float:
        a, b = self.ref_err
        return math.log2(a / b) if a > 0 and b > 0 else float("inf")

    @property
    def scale(self) -> list:
        return [max(r, a) for r, a in zip(self.ref_err, self.alt_err)]

    def to_npz_dict(self):
        d = {}
        for k, g in enumerate(self.grids):
            d[f"t{k}"] = self.t[k]
        d["grids"] = np.array(self.grids)
        d["ref_err"] = np.array(self.ref_err)
        d["truth_err"] = np.array(self.truth_err)
        d["alt_err"] = np.array(self.alt_err)
        return d

    @classmethod
    def from_npz(cls, z):
        grids = [tuple(int(v) for v in g) for g in z["grids"]]
        return cls(grids, [z[f"t{k}"] for k in range(len(grids))],
                   list(map(float, z["ref_err"])), list(map(float, z["truth_err"])),
                   list(map(float, z["alt_err"])))


def compute_truth(p: Problem) -> Truth:
    ts, ref_errs, terrs, alt_errs = [], [], [], []
    for nx, ny in p.grids:
        t, te = truth(p, nx, ny)
        h = solve_reference(p, nx, ny)
        ha = solve_reference(p, 2 * nx, 2 * ny).reshape(nx, 2, ny, 2).mean(axis=(1, 3))
        alt_errs.append(var_err(ha, t))
        ts.append(t)
        ref_errs.append(var_err(h, t))
        terrs.append(te)
    return Truth(list(p.grids), ts, ref_errs, terrs, alt_errs)


def physics_diagnostics(p: Problem, h: np.ndarray, t: np.ndarray) -> dict:
    """Discrete residual, Dirichlet-BC violation and global mass-balance error of candidate h.

    Diagnostics only: they use the reference operator, so they are reported but do not decide pass/fail.
    """
    nx, ny = h.shape
    A, b = assemble(p, nx, ny)
    r = A @ h.ravel() - b
    scale = float(np.std(t)) + 1e-300
    bc_errs = []
    for side, (sl, (fx, fy), _, _, _) in _side_geometry(p, nx, ny).items():
        bc = p.bcs[side]
        if bc.kind != "dirichlet":
            continue
        g = eval_expr(bc.value, fx, fy)
        if side == "left":
            hb = 1.5 * h[0, :] - 0.5 * h[1, :]
        elif side == "right":
            hb = 1.5 * h[-1, :] - 0.5 * h[-2, :]
        elif side == "bottom":
            hb = 1.5 * h[:, 0] - 0.5 * h[:, 1]
        else:
            hb = 1.5 * h[:, -1] - 0.5 * h[:, -2]
        bc_errs.append(float(np.sqrt(np.mean((hb - g) ** 2)) / scale))
    return {
        "residual_rel": float(np.linalg.norm(r) / (np.linalg.norm(b) + 1e-300)),
        "bc_violation": max(bc_errs) if bc_errs else 0.0,
        "mass_balance_err": float(abs(r.sum()) / (np.abs(b).sum() + 1e-300)),
    }


def score(p: Problem, tr: Truth, hs: list) -> dict:
    """Score candidate solutions hs (one per grid in tr.grids). Assumes shapes are already checked."""
    e = [var_err(h, t) for h, t in zip(hs, tr.t)]
    if not all(math.isfinite(x) for x in e):  # huge (overflowing) outputs: no meaningful order
        order = float("nan")
    else:
        order = math.log2(e[0] / e[1]) if e[0] > 0 and e[1] > 0 else float("inf")
    tol = [max(SLACK * s, FLOOR) for s in tr.scale]
    ok_mag = all(ek <= tk for ek, tk in zip(e, tol))
    close = e[1] <= max(CLOSE * tr.scale[1], FLOOR)
    ok_order = close or (math.isfinite(tr.ref_order) and order >= tr.ref_order - ORDER_TOL)
    out = {
        "err_var": e[1],
        "err_var_coarse": e[0],
        "rel_l2": rel_l2(hs[1], tr.t[1]),
        "order": order,
        "ref_err": tr.ref_err[1],
        "alt_err": tr.alt_err[1],
        "ref_order": tr.ref_order,
        "order_gap": tr.ref_order - order,
        "err_ratio": max(ek / max(s, FLOOR / SLACK) for ek, s in zip(e, tr.scale)),
        "numerical_pass": bool(ok_mag and ok_order),
        "ok_magnitude": bool(ok_mag),
        "ok_order": bool(ok_order),
    }
    out.update(physics_diagnostics(p, hs[1], tr.t[1]))
    return out
