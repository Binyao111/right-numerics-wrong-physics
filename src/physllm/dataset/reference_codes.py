"""Programmatic solver source code for a Problem.

Correct styles (all conservative, second order):
  vector  : vectorised two-point-flux FV, harmonic face conductivity, COO assembly
  loop    : explicit cell loop with lil_matrix, harmonic face conductivity
  ghost   : ghost-cell Dirichlet treatment, harmonic face conductivity, scipy.sparse.diags assembly
Mutants (expected to FAIL the verifier unless the bug is harmless for that problem):
  arith      : arithmetic face average (only wrong for discontinuous K)
  facek      : K sampled at face midpoints (only wrong for discontinuous K)
  dir_center : Dirichlet value imposed at the first cell center
  dir_full   : Dirichlet face distance dx instead of dx/2
  flux_sign  : prescribed boundary flux with the wrong sign
  src_sign   : source term with the wrong sign
  node_grid  : evaluates coefficients at node coordinates i*dx instead of cell centers
"""
from __future__ import annotations

from ..pde.problem import Problem

HEADER = """import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy import sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh, pi, e, where, minimum, maximum
from numpy import abs as Abs

LX, LY = @LX@, @LY@


def kxx(x, y):
    return 0 * x + 0 * y + (@KX@)


def kyy(x, y):
    return 0 * x + 0 * y + (@KY@)


def source(x, y):
    return @SRC_SIGN@(0 * x + 0 * y + (@F@))


# (kind, value): "dirichlet" -> head, "flux" -> outward normal Darcy flux (-K grad h).n
BOUNDARY = {
    "left": ("@BL_KIND@", lambda x, y: 0 * x + 0 * y + (@BL@)),
    "right": ("@BR_KIND@", lambda x, y: 0 * x + 0 * y + (@BR@)),
    "bottom": ("@BB_KIND@", lambda x, y: 0 * x + 0 * y + (@BB@)),
    "top": ("@BT_KIND@", lambda x, y: 0 * x + 0 * y + (@BT@)),
}
"""

VECTOR = """

def solve(nx, ny):
    dx, dy = LX / nx, LY / ny
    xc = (np.arange(nx) + @OFF@) * dx
    yc = (np.arange(ny) + @OFF@) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    kx, ky = kxx(X, Y), kyy(X, Y)
    idx = np.arange(nx * ny).reshape(nx, ny)
    diag = np.zeros((nx, ny))
    rhs = source(X, Y) * dx * dy
    rows, cols, vals = [], [], []

@FACEK@
    tx = kfx * dy / dx
    ty = kfy * dx / dy
    diag[:-1, :] += tx
    diag[1:, :] += tx
    diag[:, :-1] += ty
    diag[:, 1:] += ty
    for a, b, t in ((idx[:-1, :], idx[1:, :], tx), (idx[:, :-1], idx[:, 1:], ty)):
        rows += [a.ravel(), b.ravel()]
        cols += [b.ravel(), a.ravel()]
        vals += [-t.ravel(), -t.ravel()]

    sides = {
        "left": ((0, slice(None)), np.zeros(ny), yc, kx[0, :], dx, dy),
        "right": ((nx - 1, slice(None)), np.full(ny, LX), yc, kx[-1, :], dx, dy),
        "bottom": ((slice(None), 0), xc, np.zeros(nx), ky[:, 0], dy, dx),
        "top": ((slice(None), ny - 1), xc, np.full(nx, LY), ky[:, -1], dy, dx),
    }
    fixed = {}
    nb = {}
    for name, (sl, fx, fy, kb, d, area) in sides.items():
        kind, fun = BOUNDARY[name]
        val = fun(fx, fy)
        if kind == "dirichlet":
@DIRICHLET@
        else:
            rhs[sl] -= @FLUX_SIGN@val * area

    inner = {"left": (1, slice(None)), "right": (nx - 2, slice(None)),
             "bottom": (slice(None), 1), "top": (slice(None), ny - 2)}
    for name, (sl, t) in nb.items():
        rows.append(np.ravel(idx[sl]))
        cols.append(np.ravel(idx[inner[name]]))
        vals.append(-np.ravel(t))
    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(diag.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nx * ny, nx * ny)).tolil()
    b = rhs.ravel()
    for sl, val in fixed.values():
        for p, v in zip(np.atleast_1d(idx[sl]), np.atleast_1d(val)):
            A.rows[p], A.data[p] = [p], [1.0]
            b[p] = v
    return spla.spsolve(A.tocsc(), b).reshape(nx, ny)
"""

FACEK = {
    "harmonic": "    kfx = 2 * kx[:-1, :] * kx[1:, :] / (kx[:-1, :] + kx[1:, :])\n"
                "    kfy = 2 * ky[:, :-1] * ky[:, 1:] / (ky[:, :-1] + ky[:, 1:])",
    "arith": "    kfx = 0.5 * (kx[:-1, :] + kx[1:, :])\n    kfy = 0.5 * (ky[:, :-1] + ky[:, 1:])",
    "facek": "    kfx = kxx(0.5 * (X[:-1, :] + X[1:, :]), Y[:-1, :])\n"
             "    kfy = kyy(X[:, :-1], 0.5 * (Y[:, :-1] + Y[:, 1:]))",
}
DIRICHLET = {
    "half": "            t = kb * area / (d / 2)\n            diag[sl] += t\n            rhs[sl] += t * val",
    "full": "            t = kb * area / d\n            diag[sl] += t\n            rhs[sl] += t * val",
    "center": "            fixed[name] = (sl, val)",
    # second-order one-sided boundary gradient: dh/dn ~ (8 g - 9 h_P + h_PP) / (3 d)
    "quad": "            t = kb * area / (3 * d)\n            diag[sl] += 9 * t\n            rhs[sl] += 8 * t * val\n"
            "            nb[name] = (sl, t)",
}

LOOP = """

def solve(nx, ny):
    dx, dy = LX / nx, LY / ny
    n = nx * ny
    A = sp.lil_matrix((n, n))
    b = np.zeros(n)
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    kx, ky, f = kxx(X, Y), kyy(X, Y), source(X, Y)

    def harmonic(a, c):
        return 2.0 * a * c / (a + c)

    def boundary(p, name, kcell, xf, yf, dist, area):
        kind, fun = BOUNDARY[name]
        if kind == "dirichlet":
            t = kcell * area / (0.5 * dist)
            A[p, p] += t
            b[p] += t * fun(xf, yf)
        else:
            b[p] -= fun(xf, yf) * area

    for i in range(nx):
        for j in range(ny):
            p = i * ny + j
            b[p] += f[i, j] * dx * dy
            # x-direction neighbours
            for di, name, xf in ((-1, "left", 0.0), (1, "right", LX)):
                q = i + di
                if 0 <= q < nx:
                    t = harmonic(kx[i, j], kx[q, j]) * dy / dx
                    A[p, p] += t
                    A[p, q * ny + j] -= t
                else:
                    boundary(p, name, kx[i, j], xf, yc[j], dx, dy)
            # y-direction neighbours
            for dj, name, yf in ((-1, "bottom", 0.0), (1, "top", LY)):
                q = j + dj
                if 0 <= q < ny:
                    t = harmonic(ky[i, j], ky[i, q]) * dx / dy
                    A[p, p] += t
                    A[p, i * ny + q] -= t
                else:
                    boundary(p, name, ky[i, j], xc[i], yf, dy, dx)
    return spla.spsolve(A.tocsr(), b).reshape(nx, ny)
"""

GHOST = """

def solve(nx, ny):
    dx, dy = LX / nx, LY / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    kx, ky = kxx(X, Y), kyy(X, Y)
    # face conductivities padded with the boundary cell value (ghost cells mirror the boundary cell)
    kxp = np.pad(kx, ((1, 1), (0, 0)), mode="edge")
    kyp = np.pad(ky, ((0, 0), (1, 1)), mode="edge")
    kw = 2 * kxp[:-2] * kxp[1:-1] / (kxp[:-2] + kxp[1:-1]) / dx**2
    ke = 2 * kxp[2:] * kxp[1:-1] / (kxp[2:] + kxp[1:-1]) / dx**2
    ks = 2 * kyp[:, :-2] * kyp[:, 1:-1] / (kyp[:, :-2] + kyp[:, 1:-1]) / dy**2
    kn = 2 * kyp[:, 2:] * kyp[:, 1:-1] / (kyp[:, 2:] + kyp[:, 1:-1]) / dy**2
    rhs = source(X, Y).copy()
    cw, ce, cs, cn = kw.copy(), ke.copy(), ks.copy(), kn.copy()
    center = kw + ke + ks + kn

    def apply(name, coef, sl, xf, yf, h):
        kind, fun = BOUNDARY[name]
        val = fun(xf, yf)
        c = coef[sl]
        if kind == "dirichlet":
            # ghost value h_g = 2 g - h_P  =>  c (h_P - h_g) = 2 c (h_P - g)
            center[sl] += c
            rhs[sl] += 2 * c * val
        else:
            # flux through the face fixed: remove the neighbour coupling
            center[sl] -= c
            rhs[sl] -= val / h
        coef[sl] = 0.0

    apply("left", cw, (0, slice(None)), np.zeros(ny), y, dx)
    apply("right", ce, (nx - 1, slice(None)), np.full(ny, LX), y, dx)
    apply("bottom", cs, (slice(None), 0), x, np.zeros(nx), dy)
    apply("top", cn, (slice(None), ny - 1), x, np.full(nx, LY), dy)

    n = nx * ny
    A = sp.diags(
        [center.ravel(), -ce.ravel()[:-ny], -cw.ravel()[ny:], -cn.ravel()[:-1], -cs.ravel()[1:]],
        [0, ny, -ny, 1, -1], shape=(n, n), format="csr",
    )
    return spla.spsolve(A.tocsc(), rhs.ravel()).reshape(nx, ny)
"""

CORRECT_STYLES = ("vector", "loop", "ghost")
# correct but numerically different schemes (used to calibrate the tolerance, not as SFT targets)
ALT_STYLES = ("dirquad", "sub2")
MUTANTS = ("arith", "facek", "dir_center", "dir_full", "flux_sign", "src_sign", "node_grid")

SUB2 = """

def solve(nx, ny):
    # solve on a 2x refined grid and average each 2x2 block back to the requested cells
    hf = _solve_fine(2 * nx, 2 * ny)
    return hf.reshape(nx, 2, ny, 2).mean(axis=(1, 3))
"""


def render(p: Problem, style: str = "vector") -> str:
    sub = {"@LX@": repr(float(p.Lx)), "@LY@": repr(float(p.Ly)), "@KX@": p.kx, "@KY@": p.ky, "@F@": p.f,
           "@SRC_SIGN@": "-" if style == "src_sign" else ""}
    for tag, side in (("BL", "left"), ("BR", "right"), ("BB", "bottom"), ("BT", "top")):
        sub[f"@{tag}_KIND@"] = p.bcs[side].kind
        sub[f"@{tag}@"] = p.bcs[side].value
    if style == "loop":
        body = LOOP
    elif style == "ghost":
        body = GHOST
    else:
        body = VECTOR
        sub["@FACEK@"] = FACEK.get(style, FACEK["harmonic"])
        sub["@DIRICHLET@"] = DIRICHLET[{"dir_full": "full", "dir_center": "center",
                                        "dirquad": "quad"}.get(style, "half")]
        sub["@FLUX_SIGN@"] = "-" if style == "flux_sign" else ""
        sub["@OFF@"] = "0.0" if style == "node_grid" else "0.5"
        if style == "sub2":
            body = VECTOR.replace("def solve(nx, ny):", "def _solve_fine(nx, ny):") + SUB2
    code = HEADER + body
    for k, v in sub.items():
        code = code.replace(k, v)
    return code
