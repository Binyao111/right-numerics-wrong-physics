"""Trusted cell-centered finite-volume reference solver for 2-D Darcy flow.

Discretisation (two-point flux approximation):
  * unknowns at cell centers, h[i, j] ~ h(x_i, y_j), shape (nx, ny)
  * interior face transmissibility uses the harmonic mean of the two cell conductivities
  * Dirichlet faces: flux = K_cell * (h_cell - g_face) / (d/2) * area
  * flux faces: prescribed outward flux moves to the right-hand side
Second-order accurate for smooth K and for piecewise-constant K whose jumps lie on cell faces.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .problem import Problem, eval_expr


def _side_geometry(p: Problem, nx: int, ny: int):
    """Per side: (index slice into (nx, ny) arrays, face-point coords, half distance, face area, K component)."""
    dx, dy = p.Lx / nx, p.Ly / ny
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    return {
        "left":   ((0, slice(None)), (np.zeros(ny), yc), dx / 2, dy, "kx"),
        "right":  ((nx - 1, slice(None)), (np.full(ny, p.Lx), yc), dx / 2, dy, "kx"),
        "bottom": ((slice(None), 0), (xc, np.zeros(nx)), dy / 2, dx, "ky"),
        "top":    ((slice(None), ny - 1), (xc, np.full(nx, p.Ly)), dy / 2, dx, "ky"),
    }


def assemble(p: Problem, nx: int, ny: int, face_avg: str = "harmonic"):
    """Return (A, b) with A h.ravel() = b (C-order flattening of the (nx, ny) array).

    face_avg="arith" (arithmetic face conductivity) exists only for diagnostics / salience checks.
    """
    dx, dy = p.Lx / nx, p.Ly / ny
    X, Y = p.cell_centers(nx, ny)
    k = {"kx": eval_expr(p.kx, X, Y), "ky": eval_expr(p.ky, X, Y)}
    if np.any(k["kx"] <= 0) or np.any(k["ky"] <= 0):
        raise ValueError("conductivity must be positive")
    b = eval_expr(p.f, X, Y) * dx * dy
    idx = np.arange(nx * ny).reshape(nx, ny)
    diag = np.zeros((nx, ny))
    rows, cols, vals = [], [], []

    def harm(a, c):
        return 2.0 * a * c / (a + c) if face_avg == "harmonic" else 0.5 * (a + c)

    # x-faces between (i, j) and (i+1, j)
    tx = harm(k["kx"][:-1, :], k["kx"][1:, :]) * dy / dx
    diag[:-1, :] += tx
    diag[1:, :] += tx
    rows += [idx[:-1, :].ravel(), idx[1:, :].ravel()]
    cols += [idx[1:, :].ravel(), idx[:-1, :].ravel()]
    vals += [-tx.ravel(), -tx.ravel()]
    # y-faces between (i, j) and (i, j+1)
    ty = harm(k["ky"][:, :-1], k["ky"][:, 1:]) * dx / dy
    diag[:, :-1] += ty
    diag[:, 1:] += ty
    rows += [idx[:, :-1].ravel(), idx[:, 1:].ravel()]
    cols += [idx[:, 1:].ravel(), idx[:, :-1].ravel()]
    vals += [-ty.ravel(), -ty.ravel()]

    for side, (sl, (fx, fy), half, area, comp) in _side_geometry(p, nx, ny).items():
        bc = p.bcs[side]
        val = eval_expr(bc.value, fx, fy)
        if bc.kind == "dirichlet":
            t = k[comp][sl] * area / half
            diag[sl] += t
            b[sl] += t * val
        else:
            b[sl] -= val * area

    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(diag.ravel())
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny)
    )
    return A, b.ravel()


def solve_reference(p: Problem, nx: int, ny: int, face_avg: str = "harmonic") -> np.ndarray:
    A, b = assemble(p, nx, ny, face_avg)
    return spla.spsolve(A.tocsc(), b).reshape(nx, ny)


def _sample_centers(h_fine: np.ndarray, r: int) -> np.ndarray:
    """Values of a fine grid (refined by odd factor r) at the coarse cell centers."""
    assert r % 2 == 1
    o = (r - 1) // 2
    return h_fine[o::r, o::r]


def truth(p: Problem, nx: int, ny: int):
    """Trusted solution at the (nx, ny) cell centers and an estimate of its own error.

    MMS problems: analytic solution (error 0).
    Otherwise: Richardson extrapolation of the reference solver on grids refined by 3x and 5x,
    whose cell centers coincide with the coarse ones.
    """
    X, Y = p.cell_centers(nx, ny)
    if p.exact is not None:
        return eval_expr(p.exact, X, Y), 0.0
    h3 = _sample_centers(solve_reference(p, 3 * nx, 3 * ny), 3)
    h5 = _sample_centers(solve_reference(p, 5 * nx, 5 * ny), 5)
    t = (25.0 * h5 - 9.0 * h3) / 16.0
    scale = np.linalg.norm(t - t.mean()) + 1e-300
    return t, float(np.linalg.norm(h5 - t) / scale)
