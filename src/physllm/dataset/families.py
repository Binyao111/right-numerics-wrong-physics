"""Random problem families for 2-D steady Darcy flow.

Family axes (stored in Problem.family):
  k    : const | smooth | layered | inclusion | aniso
  src  : none | recharge | smooth | wells | mms
  bc   : dirichlet_all | dirichlet_noflow | mixed_flux
  dom  : unit | rect
  mode : mms (analytic manufactured solution) | reference (Richardson-extrapolated fine-grid truth)

Out-of-distribution (held-out) combinations never appear in train/val/test_id:
  * inclusion conductivity + well sources
  * anisotropic conductivity + prescribed-flux boundaries
  * layered conductivity on a non-square domain
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

from ..pde.problem import BC, SIDES, Problem

X, Y = sp.symbols("x y")
SIDE_COORD = {"left": "x = 0", "right": "x = {Lx}", "bottom": "y = 0", "top": "y = {Ly}"}
OPPOSITE = {"left": "right", "right": "left", "bottom": "top", "top": "bottom"}


def is_ood(fam: dict) -> bool:
    return (
        (fam["k"] == "inclusion" and fam["src"] == "wells")
        or (fam["k"] == "aniso" and fam["bc"] == "mixed_flux")
        or (fam["k"] == "layered" and fam["dom"] == "rect")
    )


def fmt(v: float) -> str:
    s = "%.6g" % v
    return s


def nice(v: float, sig: int = 2) -> float:
    return float("%.*g" % (sig, v))


def rat(v: float) -> sp.Expr:
    return sp.nsimplify(fmt(v), rational=True)


def sstr(e: sp.Expr) -> str:
    e = sp.sympify(e)
    if e.is_number:
        return "%.12g" % float(e)
    return re.sub(r"\bE\b", "exp(1)", sp.sstr(e))  # sympy prints Euler's number as E


# ----------------------------------------------------------------------------- domain
def sample_domain(rng, dom: str):
    if dom == "unit":
        return 1.0, 1.0, (32, 32), 1.0
    rx, ry = [(2, 1), (1, 2), (3, 2), (2, 3), (3, 1)][rng.integers(5)]
    m = min(rx, ry)
    scale = [1.0, 1.0, 0.5, 10.0, 100.0][rng.integers(5)]
    Lx, Ly = scale * rx / m, scale * ry / m
    grid = (32 * rx // m, 32 * ry // m)
    return Lx, Ly, grid, scale


# ----------------------------------------------------------------------------- conductivity
def smooth_field(rng, K0, Lx, Ly) -> tuple[sp.Expr, str]:
    xn, yn = X / rat(Lx), Y / rat(Ly)
    form = rng.integers(4)
    if form == 0:
        a = rat(nice(rng.uniform(0.3, 0.8)))
        return rat(K0) * (1 + a * sp.sin(2 * sp.pi * xn) * sp.sin(sp.pi * yn)), "sin"
    if form == 1:
        a, b = (rat(nice(rng.uniform(-1.5, 1.5))) for _ in range(2))
        return rat(K0) * sp.exp(a * xn + b * yn), "exp"
    if form == 2:
        a, b = (rat(nice(rng.uniform(0.2, 2.0))) for _ in range(2))
        return rat(K0) * (1 + a * xn**2 + b * yn), "poly"
    a = rat(nice(rng.uniform(0.3, 0.8)))
    c, d = rng.integers(1, 3), rng.integers(0, 3)
    return rat(K0) * (1 + a * sp.cos(c * sp.pi * xn + d * sp.pi * yn)), "cos"


def sample_conductivity(rng, k: str, Lx, Ly, mode: str):
    """Return (kx_expr, ky_expr, desc, sympy (kx, ky) or None)."""
    K0 = nice(10 ** rng.uniform(-1, 1.3))
    if k == "const":
        e = rat(K0)
        return fmt(K0), fmt(K0), {"type": "const", "K": K0}, (e, e)
    if k == "smooth":
        e, form = smooth_field(rng, K0, Lx, Ly)
        return sstr(e), sstr(e), {"type": "smooth", "expr": sstr(e), "form": form}, (e, e)
    if k == "aniso":
        ratio = [0.05, 0.1, 0.2, 0.5, 2.0, 5.0, 10.0, 20.0][rng.integers(8)]
        Ky0 = nice(K0 * ratio)
        if mode == "mms" and rng.random() < 0.5:
            ex, _ = smooth_field(rng, K0, Lx, Ly)
            ey = rat(Ky0)
        elif rng.random() < 0.3:
            ex, ey = rat(K0), smooth_field(rng, Ky0, Lx, Ly)[0]
        else:
            ex, ey = rat(K0), rat(Ky0)
        return sstr(ex), sstr(ey), {"type": "aniso", "kx": sstr(ex), "ky": sstr(ey)}, (ex, ey)
    if k == "layered":
        axis = "y" if rng.random() < 0.6 else "x"
        L = Ly if axis == "y" else Lx
        nl = int(rng.integers(2, 5))
        cuts = sorted(rng.choice(np.arange(1, 8), size=nl - 1, replace=False))
        bounds = [0.0] + [L * c / 8 for c in cuts] + [L]
        vals = [nice(K0 * 10 ** rng.uniform(-1.5, 1.0)) for _ in range(nl)]
        expr = fmt(vals[-1])
        for b, v in zip(reversed(bounds[1:-1]), reversed(vals[:-1])):
            expr = f"where({axis} < {fmt(b)}, {fmt(v)}, {expr})"
        desc = {"type": "layered", "axis": axis, "bounds": bounds, "values": vals}
        return expr, expr, desc, None
    if k == "inclusion":
        i0, i1 = sorted(rng.choice(np.arange(1, 8), size=2, replace=False))
        j0, j1 = sorted(rng.choice(np.arange(1, 8), size=2, replace=False))
        box = [Lx * i0 / 8, Lx * i1 / 8, Ly * j0 / 8, Ly * j1 / 8]
        factor = [0.001, 0.01, 0.05, 0.1, 10.0, 50.0, 100.0][rng.integers(7)]
        Kin = nice(K0 * factor)
        expr = (f"where((x > {fmt(box[0])}) & (x < {fmt(box[1])}) & (y > {fmt(box[2])}) & "
                f"(y < {fmt(box[3])}), {fmt(Kin)}, {fmt(K0)})")
        desc = {"type": "inclusion", "K": K0, "Kin": Kin, "box": box}
        return expr, expr, desc, None
    raise ValueError(k)


# ----------------------------------------------------------------------------- MMS problems
def exact_solution(rng, Lx, Ly) -> sp.Expr:
    xn, yn = X / rat(Lx), Y / rat(Ly)
    H0 = rat(nice(rng.uniform(0, 20)))
    A = rat(nice(rng.uniform(0.5, 3.0) * rng.choice([-1, 1])))
    c = rat(nice(rng.uniform(-2, 2)))
    form = rng.integers(4)
    if form == 0:
        a, b = rng.integers(1, 3), rat(rng.choice([0.5, 1.0, 1.5]))
        return H0 + A * sp.sin(a * sp.pi * xn) * sp.cos(b * sp.pi * yn) + c * xn
    if form == 1:
        x0, y0 = (rat(nice(rng.uniform(0.25, 0.75))) for _ in range(2))
        w = rat(nice(rng.uniform(0.05, 0.2)))
        return H0 + A * sp.exp(-((xn - x0) ** 2 + (yn - y0) ** 2) / w)
    if form == 2:
        b = rat(nice(rng.uniform(-1, 1)))
        return H0 + A * xn * (1 - xn) * sp.exp(b * yn) + c * yn
    a, b = rat(rng.choice([0.5, 1.0, 1.5])), rat(rng.choice([0.5, 1.0]))
    return H0 + A * sp.cos(a * sp.pi * xn + b * sp.pi * yn) + c * xn * yn


def mms_bcs(rng, bc: str, h, kx, ky, Lx, Ly):
    Lx_, Ly_ = rat(Lx), rat(Ly)
    n_flux = 0 if bc == "dirichlet_all" else int(rng.integers(1, 3))
    flux_sides = set(rng.choice(SIDES, size=n_flux, replace=False)) if n_flux else set()
    hx, hy = sp.diff(h, X), sp.diff(h, Y)
    out_flux = {  # (-K grad h) . n_out
        "left": (kx * hx).subs(X, 0), "right": (-kx * hx).subs(X, Lx_),
        "bottom": (ky * hy).subs(Y, 0), "top": (-ky * hy).subs(Y, Ly_),
    }
    trace = {"left": h.subs(X, 0), "right": h.subs(X, Lx_), "bottom": h.subs(Y, 0), "top": h.subs(Y, Ly_)}
    bcs, desc = {}, {}
    for s in SIDES:
        if s in flux_sides:
            e = sstr(sp.simplify(out_flux[s]))
            bcs[s] = BC("flux", e)
            desc[s] = {"kind": "flux_formula", "expr": e}
        else:
            e = sstr(trace[s])
            bcs[s] = BC("dirichlet", e)
            desc[s] = {"kind": "dirichlet_formula", "expr": e}
    return bcs, desc


# ----------------------------------------------------------------------------- reference-mode pieces
def sample_source(rng, src: str, Lx, Ly, scale):
    if src == "none":
        return "0", {"type": "none"}
    if src == "recharge":
        R = nice(10 ** rng.uniform(-3, 0)) * rng.choice([1, 1, -1])
        return fmt(R), {"type": "recharge", "R": R}
    if src == "smooth":
        e, _ = smooth_field(rng, nice(10 ** rng.uniform(-1.5, 0.5)), Lx, Ly)
        if rng.random() < 0.5:
            e = e - e.subs({X: rat(Lx) / 2, Y: rat(Ly) / 2})  # zero at the center: sources and sinks
        return sstr(e), {"type": "smooth", "expr": sstr(e)}
    if src == "wells":
        nw = int(rng.integers(1, 3))
        Lm = min(Lx, Ly)
        s = nice(rng.uniform(0.06, 0.1) * Lm)
        wells, terms = [], []
        for _ in range(nw):
            xw, yw = nice(rng.uniform(0.25, 0.75) * Lx), nice(rng.uniform(0.25, 0.75) * Ly)
            Q = nice(10 ** rng.uniform(-1, 1) * Lm**2 * 0.1)
            sign = 1 if rng.random() < 0.5 else -1
            wells.append({"x": xw, "y": yw, "Q": Q, "kind": "injection" if sign > 0 else "pumping"})
            terms.append(f"{'+' if sign > 0 else '-'}{fmt(Q)}/(2*pi*{fmt(s)}**2)*exp(-((x - {fmt(xw)})**2 + (y - {fmt(yw)})**2)/(2*{fmt(s)}**2))")
        R = 0.0
        if rng.random() < 0.3:
            R = nice(10 ** rng.uniform(-3, -1))
            terms.append(f"+{fmt(R)}")
        expr = " ".join(terms).lstrip("+")
        return expr, {"type": "wells", "wells": wells, "sigma": s, "R": R}
    raise ValueError(src)


def boundary_value(rng, Lx, Ly, scale):
    """Smooth background head g(x, y) used consistently on all Dirichlet sides."""
    H0 = nice(rng.uniform(1, 100) if scale >= 10 else rng.uniform(0, 20), 3)
    gx = nice(rng.uniform(-1, 1) * (scale if scale >= 10 else 2))
    gy = nice(rng.uniform(-1, 1) * (scale if scale >= 10 else 2))
    xn = "x" if Lx == 1 else f"x/{fmt(Lx)}"
    yn = "y" if Ly == 1 else f"y/{fmt(Ly)}"
    return f"{fmt(H0)} + {fmt(gx)}*{xn} + {fmt(gy)}*{yn}"


def ref_bcs(rng, bc: str, src: str, Lx, Ly, scale):
    bcs, desc = {}, {}
    if bc == "dirichlet_all":
        g = boundary_value(rng, Lx, Ly, scale)
        for s in SIDES:
            bcs[s] = BC("dirichlet", g)
            desc[s] = {"kind": "dirichlet_formula", "expr": g, "shared": True}
        return bcs, desc
    a = ["left", "bottom"][rng.integers(2)]
    b = OPPOSITE[a]
    H1 = nice(rng.uniform(1, 100) if scale >= 10 else rng.uniform(0, 20), 3)
    dH = nice(rng.uniform(0.5, 1.0) * (0.1 * scale if scale >= 10 else rng.uniform(1, 5)))
    others = [s for s in SIDES if s not in (a, b)]
    for s in others:
        bcs[s] = BC("flux", "0")
        desc[s] = {"kind": "noflow"}
    if bc == "dirichlet_noflow":
        H2 = nice(H1 - dH, 3) if (src in ("none",) or rng.random() < 0.8) else H1
        bcs[a], bcs[b] = BC("dirichlet", fmt(H1)), BC("dirichlet", fmt(H2))
        desc[a], desc[b] = {"kind": "dirichlet_const", "H": H1}, {"kind": "dirichlet_const", "H": H2}
        return bcs, desc
    # mixed_flux: a prescribed flux on one side, fixed head on the opposite side
    q = nice(10 ** rng.uniform(-2, 0) * (scale if scale >= 10 else 1))
    if rng.random() < 0.7:
        qout = -q if rng.random() < 0.75 else q
        bcs[a] = BC("flux", fmt(qout))
        desc[a] = {"kind": "flux_uniform", "q_out": qout}
    else:
        L = Lx if a in ("bottom", "top") else Ly
        var = "x" if a in ("bottom", "top") else "y"
        vn = var if L == 1 else f"{var}/{fmt(L)}"
        e = f"-{fmt(q)}*sin(pi*{vn})"
        bcs[a] = BC("flux", e)
        desc[a] = {"kind": "flux_formula", "expr": e, "inflow_profile": True}
    bcs[b] = BC("dirichlet", fmt(H1))
    desc[b] = {"kind": "dirichlet_const", "H": H1}
    return bcs, desc


# ----------------------------------------------------------------------------- sampling
K_TYPES = ["const", "smooth", "layered", "inclusion", "aniso"]
REF_SRC = ["none", "recharge", "smooth", "wells"]
BC_TYPES = ["dirichlet_all", "dirichlet_noflow", "mixed_flux"]


def sample_family(rng) -> dict:
    mode = "mms" if rng.random() < 0.35 else "reference"
    dom = "unit" if rng.random() < 0.5 else "rect"
    if mode == "mms":
        k = ["const", "smooth", "aniso"][rng.integers(3)]
        bc = ["dirichlet_all", "mixed_flux"][rng.integers(2)]
        src = "mms"
    else:
        k = K_TYPES[rng.integers(5)]
        src = REF_SRC[rng.integers(4)]
        bc = BC_TYPES[rng.integers(3)]
        if src == "none" and bc == "dirichlet_all" and k == "const":
            src = "recharge"  # linear background head would otherwise be the exact (trivial) solution
    return {"k": k, "src": src, "bc": bc, "dom": dom, "mode": mode}


def sample_problem(rng, pid: str, seed: int, fam: dict) -> Problem:
    Lx, Ly, grid, scale = sample_domain(rng, fam["dom"])
    units = fam["mode"] == "reference" and rng.random() < 0.5
    kx, ky, kdesc, ksym = sample_conductivity(rng, fam["k"], Lx, Ly, fam["mode"])
    if fam["mode"] == "mms":
        h = exact_solution(rng, Lx, Ly)
        ekx, eky = ksym
        f = -(sp.diff(ekx * sp.diff(h, X), X) + sp.diff(eky * sp.diff(h, Y), Y))
        f = sp.expand(f) if len(sstr(sp.expand(f))) < len(sstr(f)) else f
        fstr = sstr(f)
        bcs, bdesc = mms_bcs(rng, fam["bc"], h, ekx, eky, Lx, Ly)
        sdesc = {"type": "formula", "expr": fstr}
        exact = sstr(h)
    else:
        fstr, sdesc = sample_source(rng, fam["src"], Lx, Ly, scale)
        bcs, bdesc = ref_bcs(rng, fam["bc"], fam["src"], Lx, Ly, scale)
        exact = None
    desc = {"k": kdesc, "src": sdesc, "bcs": bdesc, "units": units, "scale": scale}
    return Problem(pid=pid, Lx=Lx, Ly=Ly, kx=kx, ky=ky, f=fstr, bcs=bcs, family=fam,
                   exact=exact, base_grid=grid, desc=desc, seed=seed)
