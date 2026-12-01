"""Natural-language rendering of Darcy problems and the fixed task instruction."""
from __future__ import annotations

import numpy as np

from .families import fmt

SYSTEM_PROMPT = """You are an expert in numerical methods for partial differential equations and scientific Python.
Write Python code that solves the steady-state Darcy flow problem described by the user.

Governing equation: -div(K grad h) = f on the rectangle [0, Lx] x [0, Ly], where h is the hydraulic head, K the hydraulic conductivity (a scalar, or a diagonal tensor diag(K_xx, K_yy) if stated as anisotropic), and f the volumetric source term (positive = water added). The Darcy flux is q = -K grad h.

Interface requirements:
- Define a function `solve(nx, ny)` that takes only the number of grid cells in x and y and returns a NumPy array `h` of shape (nx, ny).
- Use a uniform cell-centered grid: the domain is divided into nx * ny equal cells, and h[i, j] approximates the head at the cell center x_i = (i + 0.5) * Lx / nx, y_j = (j + 0.5) * Ly / ny.
- All physical parameters (domain size, conductivity, sources, boundary conditions) are given only in the problem statement; hard-code them inside your code.
- The scheme must be conservative and second-order accurate, with boundary conditions imposed on the domain boundary (x = 0, x = Lx, y = 0, y = Ly) rather than at the first cell centers. It must remain accurate when the conductivity is discontinuous across cell faces.
- Use only numpy, scipy and the Python standard library `math` module. Do not read or write files, print, or access the network.
- Formulas in the problem use Python/NumPy syntax (e.g. sin, exp, pi, ** for powers).

Answer with a single ```python code block containing the complete code."""

INTROS = [
    "Consider steady-state groundwater flow in a confined aquifer, governed by -div(K grad h) = f for the hydraulic head h.",
    "Solve the steady Darcy flow equation -div(K grad h) = f for the hydraulic head h.",
    "We need a numerical model of steady saturated flow through a two-dimensional porous medium (Darcy's law with mass conservation).",
    "Task: compute the steady hydraulic head field for the following 2D Darcy flow problem.",
    "A hydrogeologist wants the steady-state head distribution in a 2D aquifer section described below.",
]

SIDE_NAMES = {
    "left": ["the left boundary (x = 0)", "the western edge x = 0", "the boundary x = 0"],
    "right": ["the right boundary (x = {Lx})", "the eastern edge x = {Lx}", "the boundary x = {Lx}"],
    "bottom": ["the bottom boundary (y = 0)", "the southern edge y = 0", "the boundary y = 0"],
    "top": ["the top boundary (y = {Ly})", "the northern edge y = {Ly}", "the boundary y = {Ly}"],
}


def _u(desc, kind):
    if not desc.get("units"):
        return ""
    return {"len": " m", "K": " m/day", "h": " m", "f": " 1/day", "q": " m/day", "Q": " m^2/day"}[kind]


def _side(rng, side, Lx, Ly):
    names = SIDE_NAMES[side]
    return names[rng.integers(len(names))].format(Lx=fmt(Lx), Ly=fmt(Ly))


def render_domain(rng, p) -> str:
    u = _u(p.desc, "len")
    opts = [
        f"The domain is the rectangle 0 <= x <= {fmt(p.Lx)}, 0 <= y <= {fmt(p.Ly)}{(' (lengths in' + u + ')') if u else ''}.",
        f"The aquifer occupies [0, {fmt(p.Lx)}] x [0, {fmt(p.Ly)}]{(' (lengths in' + u + ')') if u else ''}.",
        f"The computational domain is a {fmt(p.Lx)}{u} by {fmt(p.Ly)}{u} rectangle with its lower-left corner at the origin (x along the length {fmt(p.Lx)}, y along {fmt(p.Ly)}).",
    ]
    return opts[rng.integers(len(opts))]


def render_k(rng, p) -> str:
    d, u = p.desc["k"], _u(p.desc, "K")
    t = d["type"]
    if t == "const":
        return [f"The medium is homogeneous and isotropic with hydraulic conductivity K = {fmt(d['K'])}{u}.",
                f"Hydraulic conductivity is uniform: K = {fmt(d['K'])}{u} everywhere."][rng.integers(2)]
    if t == "smooth":
        return [f"The conductivity varies smoothly in space: K(x, y) = {d['expr']}.",
                f"The medium is heterogeneous and isotropic with K(x, y) = {d['expr']}{u}."][rng.integers(2)]
    if t == "aniso":
        return (f"The conductivity is anisotropic with principal axes aligned with x and y: "
                f"K_xx = {d['kx']} and K_yy = {d['ky']}{u}.")
    if t == "layered":
        ax, b, v = d["axis"], d["bounds"], d["values"]
        parts = []
        for i, val in enumerate(v):
            hi = "<=" if i == len(v) - 1 else "<"
            parts.append(f"K = {fmt(val)}{u} for {fmt(b[i])} <= {ax} {hi} {fmt(b[i + 1])}")
        orient = "horizontal layers stacked in y" if ax == "y" else "vertical layers arranged along x"
        return f"The medium consists of {len(v)} {orient}: " + "; ".join(parts) + "."
    if t == "inclusion":
        x0, x1, y0, y1 = d["box"]
        kind = "low-permeability lens" if d["Kin"] < d["K"] else "high-permeability inclusion"
        return (f"The background conductivity is K = {fmt(d['K'])}{u}, except for a rectangular {kind} "
                f"occupying {fmt(x0)} < x < {fmt(x1)}, {fmt(y0)} < y < {fmt(y1)}, where K = {fmt(d['Kin'])}{u}.")
    raise ValueError(t)


def render_src(rng, p) -> str:
    d = p.desc["src"]
    t = d["type"]
    if t == "none":
        return ["There are no internal sources or sinks (f = 0).", "No recharge or wells act inside the domain."][rng.integers(2)]
    if t == "recharge":
        R = d["R"]
        word = "recharge adds" if R > 0 else "evaporation removes"
        return f"A uniform areal {word} water at a rate of {fmt(abs(R))}{_u(p.desc, 'f')} per unit area (source term f = {fmt(R)})."
    if t in ("smooth", "formula"):
        return [f"The source term is f(x, y) = {d['expr']}.", f"The volumetric source/sink distribution is f(x, y) = {d['expr']}."][rng.integers(2)]
    if t == "wells":
        s = d["sigma"]
        lines = []
        for w in d["wells"]:
            verb = "injects water at" if w["kind"] == "injection" else "extracts water at"
            lines.append(f"a{'n' if w['kind'] == 'injection' else ''} {w['kind']} well at (x, y) = ({fmt(w['x'])}, {fmt(w['y'])}) {verb} a total rate Q = {fmt(w['Q'])}{_u(p.desc, 'Q')}")
        txt = "Wells: " + "; ".join(lines) + ". "
        txt += (f"Each well is represented by a Gaussian-distributed source of total strength Q, "
                f"f_w(x, y) = Q / (2*pi*s**2) * exp(-((x - x_w)**2 + (y - y_w)**2) / (2*s**2)) with s = {fmt(s)}, "
                f"counted positive for injection and negative for pumping.")
        if d.get("R"):
            txt += f" In addition, uniform recharge f = {fmt(d['R'])} is applied everywhere."
        return txt
    raise ValueError(t)


def render_bcs(rng, p) -> str:
    bd = p.desc["bcs"]
    u_h, u_q = _u(p.desc, "h"), _u(p.desc, "q")
    out = []
    shared = [s for s, d in bd.items() if d.get("shared")]
    if shared:
        g = bd[shared[0]]["expr"]
        out.append([f"The head is prescribed on the entire boundary as h = {g}.",
                    f"All four boundaries are Dirichlet boundaries where the head follows h(x, y) = {g}."][rng.integers(2)])
    noflow = [s for s, d in bd.items() if d["kind"] == "noflow"]
    if noflow:
        names = " and ".join(_side(rng, s, p.Lx, p.Ly) for s in noflow)
        out.append([f"{names[0].upper() + names[1:]} {'are' if len(noflow) > 1 else 'is'} impermeable (no-flow).",
                    f"No water crosses {names}."][rng.integers(2)])
    for s, d in bd.items():
        if d.get("shared") or d["kind"] == "noflow":
            continue
        name = _side(rng, s, p.Lx, p.Ly)
        k = d["kind"]
        if k == "dirichlet_const":
            out.append([f"The head on {name} is fixed at {fmt(d['H'])}{u_h}.",
                        f"{name[0].upper() + name[1:]} is held at constant head h = {fmt(d['H'])}{u_h}."][rng.integers(2)])
        elif k == "dirichlet_formula":
            out.append(f"On {name} the head is prescribed as h = {d['expr']}.")
        elif k == "flux_uniform":
            q = d["q_out"]
            if q < 0:
                out.append(f"Water enters the domain through {name} with a uniform Darcy flux of {fmt(-q)}{u_q} directed into the domain.")
            else:
                out.append(f"Water leaves the domain through {name} with a uniform outward Darcy flux of {fmt(q)}{u_q}.")
        elif k == "flux_formula":
            if d.get("inflow_profile"):
                prof = d["expr"].lstrip("-")
                out.append(f"Water enters through {name}; the inward Darcy flux varies along the boundary as {prof}.")
            else:
                out.append(f"On {name} the outward normal Darcy flux is prescribed: (-K grad h) . n = {d['expr']}, where n is the outward unit normal.")
        else:
            raise ValueError(k)
    return " ".join(out)


def render_problem(p) -> str:
    rng = np.random.default_rng(p.seed + 7919)
    body = [render_domain(rng, p), render_k(rng, p), render_src(rng, p), render_bcs(rng, p)]
    if rng.random() < 0.5:
        body[1], body[2] = body[2], body[1]
    intro = INTROS[rng.integers(len(INTROS))]
    tail = ["", " Return the head at the cell centers as described in the instructions.",
            " Implement `solve(nx, ny)`."][rng.integers(3)]
    return intro + " " + " ".join(body) + tail


def chat_messages(problem_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem_text}]
