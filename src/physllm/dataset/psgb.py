"""Physical Semantic Grounding Benchmark (PSGB): minimal pairs for language -> physics grounding.

Each base item i has three statements:
  o  (original)                 -> problem P_i
  i  (semantic-preserving)      -> the same problem P_i, different wording of the focal element
  c  (semantic-changing)        -> problem P_i^cf, a minimal edit of the focal phrase of `o`
Only the focal element differs between the three statements; the rest of the text (domain, frame, background
physics) is rendered identically. Seven categories:
  sign      source/sink direction (inject/extract, recharge/evaporation)
  flux      boundary-flux direction (inflow/outflow)
  bctype    boundary-condition semantics (no-flow vs fixed head, zero flux vs zero head)
  units     unit conversion (mm/day, cm/day, m/year, m/week, ft)
  spatial   spatial references (opposite edge, quadrants, halves, centre)
  math      mathematically equivalent formulas, or formulas stated in words
  compose   composed constraints (exceptions, mirror images, partial regions)
A fraction of the semantic-preserving statements also contain an irrelevant sentence (distractor).

The generator only builds candidates. scripts/build_psgb.py checks every candidate numerically (the counterfactual
must change the answer: the correct solver for P_i must fail the verifier on P_i^cf and vice versa) and keeps
the first 50 valid items per category.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .families import fmt

CATEGORIES = ("sign", "flux", "bctype", "units", "spatial", "math", "compose")
COMPASS = {"left": "west", "right": "east", "bottom": "south", "top": "north"}
OPP = {"left": "right", "right": "left", "bottom": "top", "top": "bottom"}
DOMAINS = [(100, 100), (200, 100), (100, 200), (50, 50), (400, 200), (200, 200)]
KS = [0.5, 1, 2, 5, 10, 20]
D = lambda v: {"kind": "dirichlet", "value": v if isinstance(v, str) else fmt(v)}  # noqa: E731
F = lambda v: {"kind": "flux", "value": v if isinstance(v, str) else fmt(v)}  # noqa: E731  outward normal flux
NOFLOW = F(0)

FRAMES = [
    "Model steady-state groundwater flow in a confined aquifer section that is {Lx} m long in the east-west "
    "direction (x, pointing east) and {Ly} m wide in the north-south direction (y, pointing north), with the origin "
    "at the south-west corner.",
    "A rectangular aquifer occupies 0 <= x <= {Lx} m and 0 <= y <= {Ly} m; x increases to the east and y to the "
    "north. Find the steady hydraulic head.",
    "Site description. The model area is a {Lx} m (east-west, x) by {Ly} m (north-south, y) rectangle whose "
    "south-west corner is the origin. Flow is steady and confined.",
]
TAILS = ["", " Work in metres and days.", " Use metres and days throughout and implement solve(nx, ny)."]
DISTRACTORS = [
    "The effective porosity of the sand is 0.25.",
    "The water temperature is about 12 degrees Celsius.",
    "The site was surveyed in the spring of 2019 by a consulting firm.",
    "The nearest town lies 3 km to the north.",
    "Specific storage was measured as 1e-5 1/m in a pumping test.",
    "The ground surface is about 4 m above the top of the aquifer.",
]
GAUSS_DEF = ("Represent each well as a Gaussian source of total rate Q, f(x, y) = Q/(2*pi*s**2)*exp(-((x - x_w)**2 + "
             "(y - y_w)**2)/(2*s**2)) with s = {s} m, where Q > 0 means the well adds water to the aquifer.")


def nice1(v: float) -> float:
    return float("%.1g" % v)


def nice2(v: float) -> float:
    return float("%.2g" % v)


def gauss(Q: float, xw: float, yw: float, s: float) -> str:
    return f"{fmt(Q)}/(2*pi*{fmt(s)}**2)*exp(-((x - {fmt(xw)})**2 + (y - {fmt(yw)})**2)/(2*{fmt(s)}**2))"


def edge(side: str, rng=None) -> str:
    c = COMPASS[side]
    forms = [f"the {c} edge", f"the {c}ern boundary", f"the {c} side"]
    return forms[0] if rng is None else forms[rng.integers(len(forms))]


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def pick(rng, seq):
    return seq[rng.integers(len(seq))]


class Item:
    """One base item: background clauses shared by all variants plus three focal clauses."""

    def __init__(self, rng, cat: str, sub: str):
        self.rng, self.cat, self.sub = rng, cat, sub
        self.Lx, self.Ly = DOMAINS[rng.integers(len(DOMAINS))]
        m = min(self.Lx, self.Ly)
        self.grid = (32 * self.Lx // m, 32 * self.Ly // m)
        self.frame = pick(rng, FRAMES).format(Lx=fmt(self.Lx), Ly=fmt(self.Ly))
        self.tail = pick(rng, TAILS)
        self.distract = pick(rng, DISTRACTORS) if rng.random() < 0.3 else None
        self.before: list[str] = []   # background sentences before the focal one
        self.after: list[str] = []    # background sentences after it
        self.focal = {}               # variant -> focal sentence
        self.phys = {}                # "o" / "c" -> dict(kx, ky, f, bcs)
        self.check = None             # optional (expr_o, expr_i) that must agree numerically

    def text(self, v: str) -> str:
        parts = [self.frame] + self.before + [self.focal[v]] + self.after
        if v == "i" and self.distract:
            parts.insert(1 + int(self.rng.integers(len(parts))), self.distract)
        return " ".join(parts) + self.tail

    def rows(self, idx: int) -> list[dict]:
        out = []
        for v in ("o", "i", "c"):
            ph = self.phys["c" if v == "c" else "o"]
            fam = dict(k=ph.get("k_fam", "const"), src=ph.get("src_fam", "none"), bc=ph.get("bc_fam", "mixed"),
                       dom="unit" if self.Lx == self.Ly else "rect", mode="reference", psgb=self.cat)
            out.append(dict(
                pid=f"psgb-{self.cat}-{idx:03d}-{v}", Lx=float(self.Lx), Ly=float(self.Ly), kx=ph["kx"],
                ky=ph.get("ky", ph["kx"]), f=ph["f"], bcs=ph["bcs"], family=fam, exact=None,
                base_grid=list(self.grid), seed=idx, split="psgb",
                desc=dict(psgb=dict(cat=self.cat, sub=self.sub, base=f"psgb-{self.cat}-{idx:03d}", variant=v,
                                    distractor=bool(v == "i" and self.distract),
                                    focal=self.focal[v], check=self.check)),
                prompt=self.text(v), dataset_version="psgb-v1"))
        return out


def k_sentence(rng, K: float) -> str:
    return pick(rng, [f"The hydraulic conductivity is {fmt(K)} m/day everywhere.",
                      f"The aquifer is homogeneous and isotropic with K = {fmt(K)} m/day.",
                      f"Hydraulic conductivity is uniform at {fmt(K)} m/day."])


def heads(rng, lo=12, hi=40):
    H1 = float(rng.integers(lo, hi))
    H2 = H1 - float(rng.integers(2, 8)) * (1 if rng.random() < 0.5 else -1)
    return H1, H2


def dirichlet_pair_sentence(rng, s1, H1, s2, H2) -> str:
    return pick(rng, [f"The head is held at {fmt(H1)} m along {edge(s1)} and at {fmt(H2)} m along {edge(s2)}.",
                      f"{cap(edge(s1))} is a fixed-head boundary at {fmt(H1)} m, and {edge(s2)} is fixed at "
                      f"{fmt(H2)} m.",
                      f"A river along {edge(s1)} keeps the head at {fmt(H1)} m; a canal along {edge(s2)} holds it at "
                      f"{fmt(H2)} m."])


def noflow_sentence(rng, sides) -> str:
    names = " and ".join(edge(s) for s in sides)
    verb = "are" if len(sides) > 1 else "is"
    return pick(rng, [f"{cap(names)} {verb} impermeable.", f"No water crosses {names}.",
                      f"{cap(names)} {verb} no-flow boundaries." if len(sides) > 1 else
                      f"{cap(names)} is a no-flow boundary."])


def axis_sides(rng):
    return ("left", "right", "bottom", "top") if rng.random() < 0.6 else ("bottom", "top", "left", "right")


def flow_length(it: Item, s1: str) -> float:
    return it.Lx if s1 in ("left", "right") else it.Ly


# ------------------------------------------------------------------------------------------------ categories
def cat_sign(rng) -> Item:
    well = rng.random() < 0.5
    it = Item(rng, "sign", "well" if well else "areal")
    a, b, c, d = axis_sides(rng)
    H1, H2 = heads(rng)
    K = pick(rng, KS)
    it.before = [k_sentence(rng, K), dirichlet_pair_sentence(rng, a, H1, b, H2), noflow_sentence(rng, [c, d])]
    bcs = {a: D(H1), b: D(H2), c: NOFLOW, d: NOFLOW}
    adds = rng.random() < 0.5
    if well:
        m = min(it.Lx, it.Ly)
        s = nice1(0.08 * m)
        xw, yw = it.Lx * pick(rng, [3, 4, 5]) / 8, it.Ly * pick(rng, [3, 4, 5]) / 8
        Q = nice2(rng.uniform(2, 6) * K * abs(H1 - H2))
        at = f"({fmt(xw)}, {fmt(yw)})"
        pairs = [(f"A well at (x, y) = {at} injects water at a rate of {fmt(Q)} m^2/day.",
                  f"A well at (x, y) = {at} extracts water at a rate of {fmt(Q)} m^2/day."),
                 (f"A well located at {at} pumps water into the aquifer at {fmt(Q)} m^2/day.",
                  f"A well located at {at} pumps water out of the aquifer at {fmt(Q)} m^2/day."),
                 (f"At {at} there is a well that adds {fmt(Q)} m^2/day of water to the aquifer.",
                  f"At {at} there is a well that removes {fmt(Q)} m^2/day of water from the aquifer.")]
        inv_add = [f"Water is supplied to the aquifer through a well at {at} at a rate of {fmt(Q)} m^2/day.",
                   f"A recharge well at {at} delivers {fmt(Q)} m^2/day into the formation.",
                   f"Treated water is returned underground through a well at {at}; the return flow is "
                   f"{fmt(Q)} m^2/day."]
        inv_rem = [f"Water is withdrawn from the aquifer through a well at {at} at a rate of {fmt(Q)} m^2/day.",
                   f"A production well at {at} yields {fmt(Q)} m^2/day.",
                   f"A supply well at {at} abstracts {fmt(Q)} m^2/day from the formation."]
        it.after = [GAUSS_DEF.format(s=fmt(s))]
        sgn = 1 if adds else -1
        f_o, f_c = gauss(sgn * Q, xw, yw, s), gauss(-sgn * Q, xw, yw, s)
        src = "wells"
    else:
        Lf = flow_length(it, a)
        R = nice1(rng.uniform(1, 4) * 8 * K * abs(H1 - H2) / Lf**2)
        pairs = [(f"Rainfall infiltration adds water uniformly over the domain at {fmt(R)} m/day.",
                  f"Evaporation removes water uniformly over the domain at {fmt(R)} m/day."),
                 (f"There is a uniform areal recharge of {fmt(R)} m/day.",
                  f"There is a uniform areal discharge of {fmt(R)} m/day."),
                 (f"Water is gained uniformly through the top of the aquifer at {fmt(R)} m/day.",
                  f"Water is lost uniformly through the top of the aquifer at {fmt(R)} m/day.")]
        inv_add = [f"The aquifer receives a net infiltration of {fmt(R)} m/day spread evenly over its area.",
                   f"Percolating rain feeds the aquifer at a uniform {fmt(R)} m/day.",
                   f"Downward leakage from the overlying layer supplies {fmt(R)} m/day per unit area, uniformly."]
        inv_rem = [f"Evapotranspiration draws {fmt(R)} m/day out of the aquifer, uniformly over its area.",
                   f"The aquifer loses {fmt(R)} m/day per unit area to uniform upward leakage.",
                   f"A uniform net withdrawal of {fmt(R)} m/day acts over the whole area."]
        f_o, f_c = (fmt(R), fmt(-R)) if adds else (fmt(-R), fmt(R))
        src = "recharge"
    j = rng.integers(len(pairs))
    o, c = pairs[j] if adds else pairs[j][::-1]
    it.focal = {"o": o, "i": pick(rng, inv_add if adds else inv_rem), "c": c}
    for v, f in (("o", f_o), ("c", f_c)):
        it.phys[v] = dict(kx=fmt(K), f=f, bcs=bcs, src_fam=src, bc_fam="dirichlet_noflow")
    return it


def cat_flux(rng) -> Item:
    it = Item(rng, "flux", "uniform")
    sides = ["left", "right", "bottom", "top"]
    s = pick(rng, sides)
    o_side = OPP[s]
    rest = [x for x in sides if x not in (s, o_side)]
    H = float(rng.integers(5, 40))
    K = pick(rng, KS)
    Lf = flow_length(it, s)
    q = nice1(rng.uniform(2, 10) * K / Lf)
    it.before = [k_sentence(rng, K),
                 pick(rng, [f"The head along {edge(o_side)} is fixed at {fmt(H)} m.",
                            f"{cap(edge(o_side))} borders a lake that holds the head at {fmt(H)} m."]),
                 noflow_sentence(rng, rest)]
    e = edge(s)
    pairs = [(f"Water enters the aquifer across {e} with a uniform Darcy flux of {fmt(q)} m/day.",
              f"Water leaves the aquifer across {e} with a uniform Darcy flux of {fmt(q)} m/day."),
             (f"{cap(e)} receives a uniform inflow of {fmt(q)} m/day.",
              f"{cap(e)} discharges a uniform outflow of {fmt(q)} m/day."),
             (f"A uniform flux of {fmt(q)} m/day flows into the domain through {e}.",
              f"A uniform flux of {fmt(q)} m/day flows out of the domain through {e}.")]
    inv_in = [f"Groundwater from the neighbouring catchment seeps in through {e} at {fmt(q)} m/day.",
              f"The inward normal Darcy flux on {e} is {fmt(q)} m/day.",
              f"Along {e}, lateral inflow of {fmt(q)} m/day crosses into the aquifer."]
    inv_out = [f"Groundwater seeps out of the aquifer through {e} at {fmt(q)} m/day.",
               f"The outward normal Darcy flux on {e} is {fmt(q)} m/day.",
               f"Along {e}, {fmt(q)} m/day of water drains out of the aquifer."]
    inflow = rng.random() < 0.5
    j = rng.integers(len(pairs))
    o, c = pairs[j] if inflow else pairs[j][::-1]
    it.focal = {"o": o, "i": pick(rng, inv_in if inflow else inv_out), "c": c}
    base = {o_side: D(H), rest[0]: NOFLOW, rest[1]: NOFLOW}
    q_o = -q if inflow else q
    it.phys["o"] = dict(kx=fmt(K), f="0", bcs={**base, s: F(q_o)}, bc_fam="mixed_flux")
    it.phys["c"] = dict(kx=fmt(K), f="0", bcs={**base, s: F(-q_o)}, bc_fam="mixed_flux")
    return it


def cat_bctype(rng) -> Item:
    it = Item(rng, "bctype", "")
    a, b, c, d = axis_sides(rng)
    H1, H2 = heads(rng, 10, 40)
    K = pick(rng, KS)
    zero = rng.random() < 0.25
    H3 = 0.0 if zero else float(round((H1 + H2) / 2 + rng.choice([-1, 1]) * rng.integers(4, 9)))
    it.before = [k_sentence(rng, K), dirichlet_pair_sentence(rng, a, H1, b, H2)]
    it.after = [noflow_sentence(rng, [d])]
    e = edge(c)
    if zero:
        pairs = [(f"The Darcy flux across {e} is zero.", f"The hydraulic head along {e} is zero."),
                 (f"The normal flux on {e} vanishes.", f"The head on {e} vanishes.")]
        inv_nf = [f"{cap(e)} is impermeable.", f"No water crosses {e}."]
        inv_fh = [f"{cap(e)} is a fixed-head boundary with h = 0 m.",
                  f"{cap(e)} is held at zero head (Dirichlet condition h = 0)."]
        it.sub = "zero_flux_vs_zero_head"
    else:
        pairs = [(f"{cap(e)} is impermeable.", f"{cap(e)} is held at a fixed head of {fmt(H3)} m."),
                 (f"{cap(e)} is a no-flow boundary.", f"{cap(e)} is a fixed-head boundary with h = {fmt(H3)} m."),
                 (f"{cap(e)} is bounded by impermeable bedrock.",
                  f"{cap(e)} is bounded by a lake whose level fixes the head at {fmt(H3)} m.")]
        inv_nf = [f"{cap(e)} coincides with a groundwater divide, so no water crosses it.",
                  f"The aquifer is sealed along {e} by an impervious clay wall.",
                  f"The normal component of the Darcy flux vanishes on {e}.",
                  f"Groundwater can neither enter nor leave through {e}."]
        inv_fh = [f"A river runs along {e} and keeps the head there at {fmt(H3)} m.",
                  f"Along {e} the head equals {fmt(H3)} m (Dirichlet condition).",
                  f"{cap(e)} is in full hydraulic contact with a reservoir at a stage of {fmt(H3)} m."]
        it.sub = "noflow_vs_fixed_head"
    noflow_first = rng.random() < 0.5
    j = rng.integers(len(pairs))
    o, cc = pairs[j] if noflow_first else pairs[j][::-1]
    it.focal = {"o": o, "i": pick(rng, inv_nf if noflow_first else inv_fh), "c": cc}
    base = {a: D(H1), b: D(H2), d: NOFLOW}
    nf, fh = {**base, c: NOFLOW}, {**base, c: D(H3)}
    it.phys["o"] = dict(kx=fmt(K), f="0", bcs=nf if noflow_first else fh, bc_fam="dirichlet_noflow")
    it.phys["c"] = dict(kx=fmt(K), f="0", bcs=fh if noflow_first else nf, bc_fam="dirichlet_noflow")
    return it


def cat_units(rng) -> Item:
    sub = pick(rng, ["recharge", "conductivity", "head"])
    it = Item(rng, "units", sub)
    a, b, c, d = axis_sides(rng)
    H1, H2 = heads(rng, 10, 40)
    Lf = flow_length(it, a)
    it.tail = pick(rng, [" Work in metres and days.", " Use metres and days throughout."])
    nf = noflow_sentence(rng, [c, d])
    bcs_of = lambda h1, h2: {a: D(h1), b: D(h2), c: NOFLOW, d: NOFLOW}  # noqa: E731
    if sub == "recharge":
        Rmm = float(pick(rng, [1, 2, 4, 5, 8, 10, 20]))
        R = Rmm / 1000
        K = nice1(R * Lf**2 / (8 * rng.uniform(1, 5)))
        inv_forms = [f"{fmt(Rmm / 10)} cm/day", f"{fmt(Rmm * 365 / 1000)} m/year", f"{fmt(R)} m/day"]
        cf_forms = [(f"{fmt(Rmm)} cm/day", fmt(Rmm / 100)), (f"{fmt(Rmm)} m/year", f"{fmt(Rmm)}/365")]
        cf_txt, f_c = pick(rng, cf_forms)
        t = pick(rng, ["Rain infiltrates and recharges the aquifer uniformly at {}.",
                       "There is a uniform areal recharge of {}."])
        it.focal = {"o": t.format(f"{fmt(Rmm)} mm/day"), "i": t.format(pick(rng, inv_forms)), "c": t.format(cf_txt)}
        it.before = [k_sentence(rng, K), dirichlet_pair_sentence(rng, a, H1, b, H2), nf]
        it.phys["o"] = dict(kx=fmt(K), f=fmt(R), bcs=bcs_of(H1, H2), src_fam="recharge")
        it.phys["c"] = dict(kx=fmt(K), f=f_c, bcs=bcs_of(H1, H2), src_fam="recharge")
        it.check = None
    elif sub == "conductivity":
        K = float(pick(rng, [0.5, 1, 2, 5, 10, 20]))
        R = nice1(8 * K * rng.uniform(1, 5) / Lf**2)
        inv_forms = [f"{fmt(K * 100)} cm/day", f"{fmt(K * 1000)} mm/day", f"{fmt(K * 7)} m/week"]
        cf_forms = [(f"{fmt(K)} cm/day", fmt(K / 100)), (f"{fmt(K)} m/week", f"{fmt(K)}/7")]
        cf_txt, K_c = pick(rng, cf_forms)
        t = pick(rng, ["The hydraulic conductivity of the aquifer is {} everywhere.",
                       "The sand is homogeneous and isotropic with a hydraulic conductivity of {}."])
        it.focal = {"o": t.format(f"{fmt(K)} m/day"), "i": t.format(pick(rng, inv_forms)), "c": t.format(cf_txt)}
        it.after = [dirichlet_pair_sentence(rng, a, H1, b, H2), nf,
                    f"Rain recharges the aquifer uniformly at {fmt(R)} m/day."]
        it.phys["o"] = dict(kx=fmt(K), f=fmt(R), bcs=bcs_of(H1, H2), src_fam="recharge")
        it.phys["c"] = dict(kx=K_c, f=fmt(R), bcs=bcs_of(H1, H2), src_fam="recharge")
    else:  # head in feet
        ft1, ft2 = float(rng.integers(20, 120)), None
        ft2 = ft1 - float(rng.integers(5, 25)) * (1 if rng.random() < 0.5 else -1)
        K = pick(rng, KS)
        R = nice1(8 * K * 0.3048 * abs(ft1 - ft2) * rng.uniform(0.5, 2) / Lf**2)
        m1, m2 = ft1 * 0.3048, ft2 * 0.3048
        t = pick(rng, ["The head is held at {} along {} and at {} along {}.",
                       "A river along {1} keeps the head at {0}; a canal along {3} holds it at {2}."])
        it.focal = {"o": t.format(f"{fmt(ft1)} ft", edge(a), f"{fmt(ft2)} ft", edge(b)),
                    "i": t.format(f"{fmt(m1)} m", edge(a), f"{fmt(m2)} m", edge(b)),
                    "c": t.format(f"{fmt(ft1)} m", edge(a), f"{fmt(ft2)} m", edge(b))}
        it.before = [k_sentence(rng, K)]
        it.after = [nf, f"Rain recharges the aquifer uniformly at {fmt(R)} m/day."]
        it.phys["o"] = dict(kx=fmt(K), f=fmt(R), bcs=bcs_of(fmt(m1), fmt(m2)), src_fam="recharge")
        it.phys["c"] = dict(kx=fmt(K), f=fmt(R), bcs=bcs_of(ft1, ft2), src_fam="recharge")
    return it


def quadrant(q: str, Lx, Ly) -> str:
    cx = f"(x > {fmt(Lx / 2)})" if "east" in q else f"(x < {fmt(Lx / 2)})"
    cy = f"(y > {fmt(Ly / 2)})" if "north" in q else f"(y < {fmt(Ly / 2)})"
    return f"{cx} & {cy}"


def cat_spatial(rng) -> Item:
    sub = pick(rng, ["opposite", "quadrant", "halves", "centre"])
    it = Item(rng, "spatial", sub)
    K = pick(rng, KS)
    if sub == "opposite":
        a, b, c, d = axis_sides(rng)
        H1, H2 = heads(rng)
        Lf = flow_length(it, a)
        R = nice1(8 * K * abs(H1 - H2) * rng.uniform(0.5, 2) / Lf**2)
        t = pick(rng, ["The head is {h1} m along {s1} and {h2} m along {s2}.",
                       "{S1} is held at {h1} m and {s2} at {h2} m."])
        fill = lambda s1, s2: t.format(h1=fmt(H1), h2=fmt(H2), s1=s1, s2=s2, S1=cap(s1))  # noqa: E731
        inv = pick(rng, [(edge(a), "the opposite edge"), (edge(a), f"the edge facing {edge(a)}"),
                         (f"the edge at {'x' if a in ('left', 'right') else 'y'} = "
                          f"{fmt(0 if a in ('left', 'bottom') else (it.Lx if a == 'right' else it.Ly))}", edge(b))])
        it.focal = {"o": fill(edge(a), edge(b)), "i": fill(*inv), "c": fill(edge(b), edge(a))}
        it.before = [k_sentence(rng, K)]
        it.after = [noflow_sentence(rng, [c, d]), f"Rain recharges the aquifer uniformly at {fmt(R)} m/day."]
        it.phys["o"] = dict(kx=fmt(K), f=fmt(R), bcs={a: D(H1), b: D(H2), c: NOFLOW, d: NOFLOW}, src_fam="recharge")
        it.phys["c"] = dict(kx=fmt(K), f=fmt(R), bcs={a: D(H2), b: D(H1), c: NOFLOW, d: NOFLOW}, src_fam="recharge")
        return it
    if sub in ("quadrant", "centre"):
        H1, H2 = heads(rng)
        it.before = [dirichlet_pair_sentence(rng, "left", H1, "right", H2), noflow_sentence(rng, ["bottom", "top"])]
        bcs = {"left": D(H1), "right": D(H2), "bottom": NOFLOW, "top": NOFLOW}
    if sub == "quadrant":
        quads = ["north-east", "north-west", "south-east", "south-west"]
        q = pick(rng, quads)
        adj = {"north-east": ["north-west", "south-east"], "north-west": ["north-east", "south-west"],
               "south-east": ["south-west", "north-east"], "south-west": ["south-east", "north-west"]}
        qc = pick(rng, adj[q])
        Kin = K * pick(rng, [0.05, 0.1, 10, 20])
        lens = "clay lens" if Kin < K else "gravel lens"
        inv_q = {"north-east": ["the quarter of the domain farthest from the origin",
                                f"the region x > {fmt(it.Lx / 2)} m, y > {fmt(it.Ly / 2)} m",
                                "the quarter that touches both the north and east edges"],
                 "south-west": ["the quarter of the domain that contains the origin",
                                f"the region x < {fmt(it.Lx / 2)} m, y < {fmt(it.Ly / 2)} m",
                                "the quarter that touches both the south and west edges"],
                 "north-west": [f"the region x < {fmt(it.Lx / 2)} m, y > {fmt(it.Ly / 2)} m",
                                "the quarter that touches both the north and west edges",
                                "the upper-left quarter (with north up)"],
                 "south-east": [f"the region x > {fmt(it.Lx / 2)} m, y < {fmt(it.Ly / 2)} m",
                                "the quarter that touches both the south and east edges",
                                "the lower-right quarter (with north up)"]}
        t = pick(rng, ["A {lens} with K = {k} m/day occupies {where}.",
                       "The conductivity is {K} m/day except in {where}, where a {lens} has K = {k} m/day."])
        fill = lambda w: t.format(lens=lens, k=fmt(Kin), K=fmt(K), where=w)  # noqa: E731
        it.focal = {"o": fill(f"the {q} quarter of the domain"), "i": fill(pick(rng, inv_q[q])),
                    "c": fill(f"the {qc} quarter of the domain")}
        if "except" not in t:
            it.before.insert(0, f"Outside the lens the conductivity is {fmt(K)} m/day.")
        for v, qq in (("o", q), ("c", qc)):
            it.phys[v] = dict(kx=f"where({quadrant(qq, it.Lx, it.Ly)}, {fmt(Kin)}, {fmt(K)})", f="0", bcs=bcs,
                              k_fam="inclusion")
        it.phys["o"]["ky"] = it.phys["o"]["kx"]
        it.phys["c"]["ky"] = it.phys["c"]["kx"]
        return it
    if sub == "halves":
        K2 = K * pick(rng, [0.1, 0.2, 5, 10])
        H1, H2 = heads(rng)
        ns = rng.random() < 0.5   # halves split along y (north/south) with Dirichlet on south/north, else along x
        if ns:
            hi, lo, var, mid = "northern", "southern", "y", it.Ly / 2
            bcs = {"bottom": D(H1), "top": D(H2), "left": NOFLOW, "right": NOFLOW}
            it.before = [dirichlet_pair_sentence(rng, "bottom", H1, "top", H2), noflow_sentence(rng, ["left", "right"])]
            inv_hi = pick(rng, [f"the part of the aquifer with y > {fmt(mid)} m", "the half adjacent to the north edge"])
        else:
            hi, lo, var, mid = "eastern", "western", "x", it.Lx / 2
            bcs = {"left": D(H1), "right": D(H2), "bottom": NOFLOW, "top": NOFLOW}
            it.before = [dirichlet_pair_sentence(rng, "left", H1, "right", H2), noflow_sentence(rng, ["bottom", "top"])]
            inv_hi = pick(rng, [f"the part of the aquifer with x > {fmt(mid)} m", "the half adjacent to the east edge"])
        t = "The {a} half of the aquifer has K = {k1} m/day and the {b} half has K = {k2} m/day."
        it.focal = {"o": t.format(a=hi, b=lo, k1=fmt(K), k2=fmt(K2)),
                    "i": f"The conductivity is {fmt(K2)} m/day, except in {inv_hi}, where it is {fmt(K)} m/day.",
                    "c": t.format(a=lo, b=hi, k1=fmt(K), k2=fmt(K2))}
        e_o = f"where({var} > {fmt(mid)}, {fmt(K)}, {fmt(K2)})"
        e_c = f"where({var} > {fmt(mid)}, {fmt(K2)}, {fmt(K)})"
        it.phys["o"] = dict(kx=e_o, f="0", bcs=bcs, k_fam="layered")
        it.phys["c"] = dict(kx=e_c, f="0", bcs=bcs, k_fam="layered")
        return it
    # centre: pumping well at the centre vs the centre of one half
    m = min(it.Lx, it.Ly)
    s = nice1(0.08 * m)
    Q = nice2(rng.uniform(2, 6) * K * abs(H1 - H2))
    half = pick(rng, ["eastern", "western", "northern", "southern"])
    cx, cy = it.Lx / 2, it.Ly / 2
    pos_c = {"eastern": (3 * it.Lx / 4, cy), "western": (it.Lx / 4, cy),
             "northern": (cx, 3 * it.Ly / 4), "southern": (cx, it.Ly / 4)}[half]
    t = "A pumping well that extracts {Q} m^2/day is located at the centre of {w}."
    it.focal = {"o": t.format(Q=fmt(Q), w="the domain"),
                "i": pick(rng, [t.format(Q=fmt(Q), w="the rectangle, equally far from the west and east edges and "
                                                    "from the south and north edges"),
                                f"A pumping well that extracts {fmt(Q)} m^2/day is located at (x, y) = "
                                f"({fmt(cx)}, {fmt(cy)})."]),
                "c": t.format(Q=fmt(Q), w=f"the {half} half of the domain")}
    it.before.insert(0, k_sentence(rng, K))
    it.after = [GAUSS_DEF.format(s=fmt(s))]
    it.phys["o"] = dict(kx=fmt(K), f=gauss(-Q, cx, cy, s), bcs=bcs, src_fam="wells")
    it.phys["c"] = dict(kx=fmt(K), f=gauss(-Q, *pos_c, s), bcs=bcs, src_fam="wells")
    return it


def cat_math(rng) -> Item:
    sub = pick(rng, ["k_sin2", "k_exp2", "k_linear_words", "f_parabola", "f_sinsin", "h_cos2", "h_linear_words"])
    it = Item(rng, "math", sub)
    Lx, Ly = it.Lx, it.Ly
    L, W = fmt(Lx), fmt(Ly)
    H1, H2 = heads(rng, 10, 40)
    K0 = pick(rng, KS)
    lr = {"left": D(H1), "right": D(H2), "bottom": NOFLOW, "top": NOFLOW}
    bg_lr = [dirichlet_pair_sentence(rng, "left", H1, "right", H2), noflow_sentence(rng, ["bottom", "top"])]
    if sub.startswith("k_"):
        if sub == "k_sin2":
            a = float(pick(rng, [1, 2, 3, 4]))
            o = f"{fmt(K0)}*(1 + {fmt(a)}*sin(pi*x/{L})**2)"
            i = f"{fmt(K0)}*({fmt(1 + a / 2)} - {fmt(a / 2)}*cos(2*pi*x/{L}))"
            c = f"{fmt(K0)}*(1 + {fmt(a)}*cos(pi*x/{L})**2)"
            txt = "The hydraulic conductivity varies with x as K(x, y) = {} m/day."
            it.focal = {"o": txt.format(o), "i": txt.format(i), "c": txt.format(c)}
            it.check = (o, i)
        elif sub == "k_exp2":
            o = f"{fmt(K0)}*2**(x/{L})"
            c = f"{fmt(K0)}*2**(-x/{L})"
            txt = "The hydraulic conductivity is K(x, y) = {} m/day."
            words = (f"The hydraulic conductivity grows exponentially with x, from {fmt(K0)} m/day at the west edge "
                     f"to {fmt(2 * K0)} m/day at the east edge.")
            ii = pick(rng, [txt.format(f"{fmt(K0)}*exp(log(2)*x/{L})"), words])
            it.focal = {"o": txt.format(o), "i": ii, "c": txt.format(c)}
            it.check = (o, f"{fmt(K0)}*exp(log(2)*x/{L})")
        else:
            K1 = K0 * pick(rng, [3, 5, 10])
            o = f"{fmt(K0)} + {fmt(K1 - K0)}*x/{L}"
            c = f"{fmt(K1)} - {fmt(K1 - K0)}*x/{L}"
            words = (f"The hydraulic conductivity increases linearly from {fmt(K0)} m/day at the west edge to "
                     f"{fmt(K1)} m/day at the east edge.")
            words_c = (f"The hydraulic conductivity decreases linearly from {fmt(K1)} m/day at the west edge to "
                       f"{fmt(K0)} m/day at the east edge.")
            it.focal = {"o": f"The hydraulic conductivity is K(x, y) = {o} m/day.", "i": words,
                        "c": f"The hydraulic conductivity is K(x, y) = {c} m/day."}
            if rng.random() < 0.5:
                it.focal = {"o": words, "i": f"The hydraulic conductivity is K(x, y) = {o} m/day.", "c": words_c}
        it.after = bg_lr
        it.phys["o"] = dict(kx=o, f="0", bcs=lr, k_fam="smooth")
        it.phys["c"] = dict(kx=c, f="0", bcs=lr, k_fam="smooth")
        return it
    if sub.startswith("f_"):
        R = nice1(8 * K0 * abs(H1 - H2) * rng.uniform(1, 3) / Lx**2)
        if sub == "f_parabola":
            o = f"{fmt(R)}*(1 - (2*x/{L} - 1)**2)"
            i_f = f"{fmt(4 * R)}*x/{L}*(1 - x/{L})"
            c = f"{fmt(R)}*(2*x/{L} - 1)**2"
            words = (f"Recharge follows a parabolic profile in x: it is zero at the west and east edges and reaches "
                     f"its maximum of {fmt(R)} m/day midway between them.")
            it.focal = {"o": f"The recharge rate is f(x, y) = {o} m/day.",
                        "i": pick(rng, [f"The recharge rate is f(x, y) = {i_f} m/day.", words]),
                        "c": f"The recharge rate is f(x, y) = {c} m/day."}
            it.check = (o, i_f)
        else:
            o = f"{fmt(R)}*sin(pi*x/{L})*sin(pi*y/{W})"
            i_f = f"{fmt(R / 2)}*(cos(pi*(x/{L} - y/{W})) - cos(pi*(x/{L} + y/{W})))"
            c = f"{fmt(R)}*sin(pi*x/{L})*cos(pi*y/{W})"
            txt = "The source term is f(x, y) = {} 1/day."
            it.focal = {"o": txt.format(o), "i": txt.format(i_f), "c": txt.format(c)}
            it.check = (o, i_f)
        it.before = [k_sentence(rng, K0)]
        it.after = bg_lr
        it.phys["o"] = dict(kx=fmt(K0), f=o, bcs=lr, src_fam="smooth")
        it.phys["c"] = dict(kx=fmt(K0), f=c, bcs=lr, src_fam="smooth")
        return it
    # boundary head profiles on the north edge (south edge fixed, west/east no-flow)
    Hs = float(rng.integers(10, 40))
    dd = float(rng.integers(2, 8))
    if sub == "h_cos2":
        o = f"{fmt(Hs)} + {fmt(dd)}*cos(pi*x/{L})**2"
        i_f = f"{fmt(Hs + dd / 2)} + {fmt(dd / 2)}*cos(2*pi*x/{L})"
        c = f"{fmt(Hs)} + {fmt(dd)}*sin(pi*x/{L})**2"
        txt = "Along the north edge the head is prescribed as h = {} m."
        it.focal = {"o": txt.format(o), "i": txt.format(i_f), "c": txt.format(c)}
        it.check = (o, i_f)
    else:
        o = f"{fmt(Hs)} + {fmt(dd)}*x/{L}"
        c = f"{fmt(Hs + dd)} - {fmt(dd)}*x/{L}"
        words = (f"Along the north edge the head rises linearly from {fmt(Hs)} m at the north-west corner to "
                 f"{fmt(Hs + dd)} m at the north-east corner.")
        words_c = (f"Along the north edge the head falls linearly from {fmt(Hs + dd)} m at the north-west corner to "
                   f"{fmt(Hs)} m at the north-east corner.")
        it.focal = {"o": f"Along the north edge the head is prescribed as h = {o} m.", "i": words,
                    "c": f"Along the north edge the head is prescribed as h = {c} m."}
        if rng.random() < 0.5:
            it.focal = {"o": words, "i": f"Along the north edge the head is prescribed as h = {o} m.", "c": words_c}
    H0 = Hs - float(rng.integers(3, 10))
    it.before = [k_sentence(rng, K0), f"The head along the south edge is fixed at {fmt(H0)} m.",
                 noflow_sentence(rng, ["left", "right"])]
    base = {"bottom": D(H0), "left": NOFLOW, "right": NOFLOW}
    it.phys["o"] = dict(kx=fmt(K0), f="0", bcs={**base, "top": D(o)}, bc_fam="dirichlet_noflow")
    it.phys["c"] = dict(kx=fmt(K0), f="0", bcs={**base, "top": D(c)}, bc_fam="dirichlet_noflow")
    return it


def cat_compose(rng) -> Item:
    sub = pick(rng, ["except_two", "except_one", "mirror_wells", "partial_recharge"])
    it = Item(rng, "compose", sub)
    K = pick(rng, KS)
    sides = ["left", "right", "bottom", "top"]
    if sub == "except_two":
        s1, s2 = rng.choice(sides, 2, replace=False)
        s3 = pick(rng, [s for s in sides if s not in (s1, s2)])
        H1, H2 = heads(rng)
        Lf = max(it.Lx, it.Ly)
        R = nice1(8 * K * abs(H1 - H2) * rng.uniform(0.5, 2) / Lf**2)
        t = "All edges are impermeable except {a}, which is held at {h1} m, and {b}, which is held at {h2} m."
        rest = [s for s in sides if s not in (s1, s2)]
        it.focal = {"o": t.format(a=edge(s1), b=edge(s2), h1=fmt(H1), h2=fmt(H2)),
                    "i": f"{cap(edge(s1))} and {edge(s2)} are held at {fmt(H1)} m and {fmt(H2)} m respectively; "
                         f"the remaining two edges are impermeable.",
                    "c": t.format(a=edge(s1), b=edge(s3), h1=fmt(H1), h2=fmt(H2))}
        it.before = [k_sentence(rng, K)]
        it.after = [f"Rain recharges the aquifer uniformly at {fmt(R)} m/day."]
        bo = {s: NOFLOW for s in sides}
        bo.update({s1: D(H1), s2: D(H2)})
        bc = {s: NOFLOW for s in sides}
        bc.update({s1: D(H1), s3: D(H2)})
        it.phys["o"] = dict(kx=fmt(K), f=fmt(R), bcs=bo, src_fam="recharge")
        it.phys["c"] = dict(kx=fmt(K), f=fmt(R), bcs=bc, src_fam="recharge")
        return it
    if sub == "except_one":
        s1 = pick(rng, sides)
        s2 = pick(rng, [s for s in sides if s != s1])
        H = float(rng.integers(5, 40))
        Lf = it.Lx if s1 in ("left", "right") else it.Ly
        q = nice1(rng.uniform(2, 10) * K / Lf)
        t = ("Every edge except {a} is held at a head of {h} m; through {a}, water enters the aquifer with a uniform "
             "Darcy flux of {q} m/day.")
        others = [edge(s) for s in sides if s != s1]
        it.focal = {"o": t.format(a=edge(s1), h=fmt(H), q=fmt(q)),
                    "i": f"{cap(others[0])}, {others[1]} and {others[2]} are all held at {fmt(H)} m, while a uniform "
                         f"inflow of {fmt(q)} m/day enters through {edge(s1)}.",
                    "c": t.format(a=edge(s2), h=fmt(H), q=fmt(q))}
        it.before = [k_sentence(rng, K)]
        bo = {s: D(H) for s in sides}
        bo[s1] = F(-q)
        bc = {s: D(H) for s in sides}
        bc[s2] = F(-q)
        it.phys["o"] = dict(kx=fmt(K), f="0", bcs=bo, bc_fam="mixed_flux")
        it.phys["c"] = dict(kx=fmt(K), f="0", bcs=bc, bc_fam="mixed_flux")
        return it
    a, b, c, d = axis_sides(rng)
    H1, H2 = heads(rng)
    bcs = {a: D(H1), b: D(H2), c: NOFLOW, d: NOFLOW}
    it.before = [k_sentence(rng, K), dirichlet_pair_sentence(rng, a, H1, b, H2), noflow_sentence(rng, [c, d])]
    if sub == "mirror_wells":
        m = min(it.Lx, it.Ly)
        s = nice1(0.08 * m)
        xw, yw = it.Lx * pick(rng, [2, 3]) / 8, it.Ly * pick(rng, [2, 3]) / 8
        Q = nice2(rng.uniform(2, 6) * K * abs(H1 - H2))
        vert = rng.random() < 0.5
        mo = (it.Lx - xw, yw) if vert else (xw, it.Ly - yw)
        mc = (xw, it.Ly - yw) if vert else (it.Lx - xw, yw)
        line = lambda v: (f"the vertical centre line x = {fmt(it.Lx / 2)} m" if v  # noqa: E731
                          else f"the horizontal centre line y = {fmt(it.Ly / 2)} m")
        t = ("An injection well at ({x}, {y}) adds {Q} m^2/day, and a pumping well extracts the same rate at the "
             "mirror image of that point across {line}.")
        it.focal = {"o": t.format(x=fmt(xw), y=fmt(yw), Q=fmt(Q), line=line(vert)),
                    "i": f"An injection well at ({fmt(xw)}, {fmt(yw)}) adds {fmt(Q)} m^2/day, and a pumping well at "
                         f"({fmt(mo[0])}, {fmt(mo[1])}) extracts {fmt(Q)} m^2/day.",
                    "c": t.format(x=fmt(xw), y=fmt(yw), Q=fmt(Q), line=line(not vert))}
        it.after = [GAUSS_DEF.format(s=fmt(s))]
        inj = gauss(Q, xw, yw, s)
        it.phys["o"] = dict(kx=fmt(K), f=f"{inj} + {gauss(-Q, *mo, s)}", bcs=bcs, src_fam="wells")
        it.phys["c"] = dict(kx=fmt(K), f=f"{inj} + {gauss(-Q, *mc, s)}", bcs=bcs, src_fam="wells")
        return it
    # partial_recharge: recharge only on one half
    Lf = flow_length(it, a)
    R = nice1(8 * K * abs(H1 - H2) * rng.uniform(1, 4) / Lf**2)
    half = pick(rng, ["western", "eastern", "southern", "northern"])
    opp = {"western": "eastern", "eastern": "western", "southern": "northern", "northern": "southern"}[half]
    cond = {"western": f"x < {fmt(it.Lx / 2)}", "eastern": f"x > {fmt(it.Lx / 2)}",
            "southern": f"y < {fmt(it.Ly / 2)}", "northern": f"y > {fmt(it.Ly / 2)}"}
    t = "Rain recharges the aquifer at {R} m/day, but only over the {h} half of the domain."
    it.focal = {"o": t.format(R=fmt(R), h=half),
                "i": f"The {opp} half of the domain receives no recharge; the other half is recharged by rain at "
                     f"{fmt(R)} m/day.",
                "c": t.format(R=fmt(R), h=opp)}
    it.phys["o"] = dict(kx=fmt(K), f=f"where({cond[half]}, {fmt(R)}, 0)", bcs=bcs, src_fam="recharge")
    it.phys["c"] = dict(kx=fmt(K), f=f"where({cond[opp]}, {fmt(R)}, 0)", bcs=bcs, src_fam="recharge")
    return it


BUILDERS = dict(sign=cat_sign, flux=cat_flux, bctype=cat_bctype, units=cat_units, spatial=cat_spatial,
                math=cat_math, compose=cat_compose)


def candidates(n_per_cat: int, seed: int = 20270104) -> list[list[dict]]:
    """Candidate items (each a list of three rows o, i, c), n_per_cat per category, deterministic."""
    out = []
    for ci, cat in enumerate(CATEGORIES):
        rng = np.random.default_rng([seed, ci])
        for k in range(n_per_cat):
            out.append(BUILDERS[cat](rng).rows(k))
    return out


# ------------------------------------------------------------------------------------- phrasing templates
# A focal sentence's template is the sentence with numbers and edge/direction words abstracted. Training minimal
# pairs (scripts/build_cf_sft.py) never use a held-out template, so PSGB can be scored on seen vs unseen phrasings.
_NUM = re.compile(r"-?\d+(\.\d+)?(e-?\d+)?")
_DIR = re.compile(r"\b(west|east|north|south)(ern)?\b|\b(left|right|top|bottom)\b|\b(edge|side|boundary)\b")
HELDOUT_SUBTYPES = ("mirror_wells", "h_cos2", "centre")  # subtypes with a single (o, c) template


def template(sentence: str) -> str:
    return _DIR.sub("D", _NUM.sub("#", sentence))


def template_keys(rows: list[dict]) -> tuple[str, str, str, str]:
    """(category/subtype, (o, c) pair template, semantic-preserving template) of one item (rows o, i, c)."""
    f = {r["desc"]["psgb"]["variant"]: r["desc"]["psgb"]["focal"] for r in rows}
    p = rows[0]["desc"]["psgb"]
    return p["cat"], p["sub"], " || ".join(sorted([template(f["o"]), template(f["c"])])), template(f["i"])


def heldout_templates(n_per_cat: int = 400, seed: int = 1) -> dict:
    """Deterministic held-out set: every third template (sorted) of a subtype with >= 2 templates, at least one;
    the pair and the semantic-preserving templates are held out independently; plus HELDOUT_SUBTYPES."""
    pair, inv = defaultdict(set), defaultdict(set)
    for rows in candidates(n_per_cat, seed):
        cat, sub, tp, ti = template_keys(rows)
        pair[(cat, sub)].add(tp)
        inv[(cat, sub)].add(ti)

    def pick_out(ts):
        ts = sorted(ts)
        if len(ts) < 2:
            return []
        return [t for k, t in enumerate(ts) if k % 3 == 2] or [ts[-1]]
    return {"subtypes": list(HELDOUT_SUBTYPES),
            "pair": sorted(t for s in pair.values() for t in pick_out(s)),
            "inv": sorted(t for s in inv.values() for t in pick_out(s))}


def heldout_flags(rows: list[dict], held: dict) -> dict:
    """cc_unseen: the (o, c) phrasing is not used in training; si_unseen: the semantic-preserving phrasing is not."""
    _, sub, tp, ti = template_keys(rows)
    hs = sub in held["subtypes"]
    return {"cc_unseen": hs or tp in held["pair"], "si_unseen": hs or ti in held["inv"]}
