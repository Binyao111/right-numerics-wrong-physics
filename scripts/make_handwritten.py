"""Hand-written independent test set (`test_hand`).

These 30 problems were written one by one, NOT produced by the template generator or by the LLM paraphraser. Their
statements deliberately use wording, structure and units that the generator never uses (e-mail and field-report
styles, quantities described in words, unit conversions, well rates that must be turned into a Gaussian source),
and several contain configurations outside the generator families (two lenses, a partial cutoff wall, recharge on a
strip, a quadrant checkerboard, flux on part of a side, linear conductivity gradients). Each statement is paired
with a structured `Problem` (the ground truth) that was written independently of the text and cross-checked by
hand. Discontinuities are placed on faces of the coarse evaluation grid, as in the generator.

    python scripts/make_handwritten.py            # writes data/problems/test_hand.jsonl
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physllm.pde.problem import Problem  # noqa: E402

D = lambda v: {"kind": "dirichlet", "value": str(v)}  # noqa: E731
F = lambda v: {"kind": "flux", "value": str(v)}  # noqa: E731  outward normal Darcy flux
NOFLOW = F(0)


def gauss(Q, x0, y0, s):
    """Gaussian source of total rate Q (Q < 0: pumping) with standard deviation s."""
    return f"{Q}/(2*pi*{s}**2)*exp(-((x - {x0})**2 + (y - {y0})**2)/(2*{s}**2))"


P = []


def add(Lx, Ly, grid, kx, f, bcs, fam, text, ky=None, exact=None):
    P.append(dict(Lx=float(Lx), Ly=float(Ly), base_grid=list(grid), kx=str(kx), ky=str(ky if ky is not None else kx),
                  f=str(f), bcs=bcs, family=dict(fam, mode="mms" if exact else "reference"), exact=exact, prompt=text))


add(1, 1, (32, 32), 1, 1, dict(left=D(0), right=D(0), bottom=D(0), top=D(0)),
    dict(k="const", src="recharge", bc="dirichlet_all", dom="unit"),
    "Textbook exercise. Take the unit square [0,1]x[0,1] filled with a homogeneous, isotropic porous medium of unit "
    "hydraulic conductivity. Water is added uniformly everywhere at a rate of 1 per unit area. The head is zero along "
    "the entire boundary. Write the steady-state Darcy solver solve(nx, ny).")

add(400, 200, (64, 32), 12, 0.002, dict(left=D(25), right=D(22), bottom=NOFLOW, top=NOFLOW),
    dict(k="const", src="recharge", bc="dirichlet_noflow", dom="rect"),
    "Field report, site A. The model area is a rectangle 400 m long in the east-west direction (x, increasing to the "
    "east) and 200 m wide north-south (y, increasing to the north), origin at the south-west corner. The sandy "
    "aquifer has a uniform hydraulic conductivity of 12 m/day. Infiltrating rain recharges it at 2 mm/day over the "
    "whole area. A river along the west side keeps the head at 25 m; a canal along the east side holds it at 22 m. "
    "The north and south sides coincide with groundwater divides, so no water crosses them. Work in metres and days.")

add(1, 1, (32, 32), "1 + 4*x", 0, dict(left=D(10), right=D(0), bottom=NOFLOW, top=NOFLOW),
    dict(k="linear", src="none", bc="dirichlet_noflow", dom="unit"),
    "In a unit square, the conductivity is isotropic and increases linearly with x from 1 at the left edge to 5 at "
    "the right edge (it does not depend on y). There are no sources. The head is 10 on the left edge and 0 on the "
    "right edge; the top and bottom edges are sealed.")

add(100, 100, (32, 32),
    "where((x > 25) & (x < 50) & (y > 50) & (y < 75), 0.05, where((x > 50) & (x < 87.5) & (y > 12.5) & (y < 37.5), 0.05, 5))",
    0, dict(left=D(30), right=D(20), bottom=NOFLOW, top=NOFLOW),
    dict(k="inclusion2", src="none", bc="dirichlet_noflow", dom="rect"),
    "A 100 m by 100 m square aquifer (x from 0 to 100 m, y from 0 to 100 m) is made of silty sand with K = 5 m/day, "
    "except for two clay lenses where K = 0.05 m/day. The first lens spans 25 < x < 50 m and 50 < y < 75 m; the "
    "second spans 50 < x < 87.5 m and 12.5 < y < 37.5 m. Constant heads of 30 m on x = 0 and 20 m on x = 100 m drive "
    "the flow; y = 0 and y = 100 m are no-flow boundaries. There is no recharge or pumping.")

add(1, 1, (32, 32), "where((x < 0.5) == (y < 0.5), 1, 10)", 0,
    dict(left=D("2*x + y"), right=D("2*x + y"), bottom=D("2*x + y"), top=D("2*x + y")),
    dict(k="checker", src="none", bc="dirichlet_all", dom="unit"),
    "Split the unit square into four equal quadrants. The lower-left and upper-right quadrants have conductivity 1, "
    "the lower-right and upper-left quadrants have conductivity 10 (isotropic). With no sources, find the steady "
    "head when the head on the whole boundary is prescribed as h = 2x + y.")

add(200, 200, (32, 32), 20, gauss(-50, 100, 120, 10), dict(left=D(40), right=D(40), bottom=D(40), top=D(40)),
    dict(k="const", src="wells", bc="dirichlet_all", dom="rect"),
    "A pumping well at (x, y) = (100 m, 120 m) withdraws 50 m^2/day (per unit aquifer thickness) from a 200 m x 200 m "
    "square aquifer with K = 20 m/day. Model the well as a Gaussian-distributed sink with standard deviation 10 m "
    "whose integral over the plane equals the pumping rate. All four edges are held at a head of 40 m.")

add(300, 150, (64, 32), 8,
    gauss(30, 100, 75, 8) + " + " + gauss(-30, 200, 75, 8),
    dict(left=D(15), right=D(15), bottom=D(15), top=D(15)),
    dict(k="aniso", src="wells", bc="dirichlet_all", dom="rect"), ky=0.8,
    text="Well doublet in a stratified aquifer. Domain: 0 <= x <= 300 m, 0 <= y <= 150 m. The conductivity is "
    "anisotropic along the coordinate axes, 8 m/day in x and ten times smaller in y. Water is injected at "
    "30 m^2/day at (100, 75) and the same amount is pumped out at (200, 75); represent each well by a normalised "
    "Gaussian with a standard deviation of 8 m. Every edge of the domain is a fixed-head boundary at 15 m.")

add(1000, 500, (64, 32), 3, "where((x > 250) & (x < 500), 0.001, 0)", dict(left=D(50), right=D(45), bottom=NOFLOW, top=NOFLOW),
    dict(k="const", src="strip", bc="dirichlet_noflow", dom="rect"),
    "Irrigation return flow: a 1000 m (x) by 500 m (y) aquifer with uniform K = 3 m/day receives recharge of "
    "0.001 m/day only beneath an irrigated strip occupying 250 m < x < 500 m (for all y); there is no recharge "
    "elsewhere. Heads are fixed at 50 m on the western boundary x = 0 and 45 m on the eastern boundary x = 1000 m. "
    "The boundaries y = 0 and y = 500 m are impervious.")

add(1, 2, (32, 64), "2 + y", 0, dict(left=F(-0.5), right=D(1), bottom=NOFLOW, top=NOFLOW),
    dict(k="linear", src="none", bc="mixed_flux", dom="rect"),
    "Domain 0 <= x <= 1, 0 <= y <= 2. The isotropic conductivity grows linearly with height, from 2 at y = 0 to 4 at "
    "y = 2. Water is pumped into the domain through the left side x = 0 at a uniform Darcy flux of 0.5 (directed "
    "into the domain). The right side x = 1 is held at head 1; the top and bottom are no-flow. No internal sources.")

add(50, 50, (32, 32), 1.5, 0.01, dict(left=NOFLOW, right=NOFLOW, bottom=F("0.2*x/50"), top=D(10)),
    dict(k="const", src="recharge", bc="mixed_flux", dom="rect"),
    "A 50 m x 50 m block (x horizontal, y vertical, origin at the bottom-left) has K = 1.5 m/day and receives "
    "uniform recharge of 0.01 m/day. The top edge y = 50 m is held at a head of 10 m. Water drains out of the block "
    "through the bottom edge y = 0 with an outward Darcy flux that grows linearly from 0 at x = 0 to 0.2 m/day at "
    "x = 50 m. The two vertical sides are impermeable.")

add(600, 300, (64, 32), "where(y < 75, 2, where(y < 225, 40, 5))", 0,
    dict(left=D(120), right=D(110), bottom=NOFLOW, top=F(-0.05)),
    dict(k="layered", src="none", bc="mixed_flux", dom="rect"),
    "US customary units are used throughout (feet and days). A vertical cross-section 600 ft long (x) and 300 ft "
    "high (y, measured upward from the base) contains three horizontal layers: a silt layer with K = 2 ft/day from "
    "the base up to 75 ft, a gravel layer with K = 40 ft/day between 75 ft and 225 ft, and a sandy cap with "
    "K = 5 ft/day from 225 ft to the top. The left end is held at a head of 120 ft and the right end at 110 ft; the "
    "base is impermeable, and infiltration enters through the top surface at 0.05 ft/day. Give the head in feet.")

add(100, 100, (32, 32), 8.64, 0.001, dict(left=D(5), right=D(5), bottom=D(5), top=D(5)),
    dict(k="const", src="recharge", bc="dirichlet_all", dom="rect"),
    "Please work in metres and days. The aquifer is a 100 m x 100 m square with hydraulic conductivity "
    "1e-4 m/s (convert it). Net recharge is 365 mm per year (use 365 days per year) and is uniform. The head on all "
    "four sides is 5 m.")

add(80, 40, (64, 32), 8.64, 0, dict(left=F(-0.2), right=NOFLOW, bottom=NOFLOW, top=D(12)),
    dict(k="const", src="none", bc="mixed_flux", dom="rect"),
    "Units: metres and days. A sand box model is 80 m long (x) and 40 m wide (y). Its conductivity was measured as "
    "0.01 cm/s. Water is injected through the face x = 0 at a Darcy flux of 0.2 m/day into the box; the face y = 40 m "
    "is connected to a reservoir at a head of 12 m; the faces y = 0 and x = 80 m are sealed.")

add(1, 1, (32, 32), "exp(2*x - y)", 0, dict(left=D(1), right=D(0), bottom=D(0.5), top=NOFLOW),
    dict(k="smooth", src="none", bc="dirichlet_noflow", dom="unit"),
    "The conductivity in the unit square is K(x, y) = e^(2x - y) (isotropic), and there are no sources. Boundary "
    "data: h = 1 on x = 0, h = 0 on x = 1, h = 0.5 on y = 0, and zero normal flux on y = 1.")

add(1, 1, (32, 32), 1, 0, dict(left=D(0), right=D(0), bottom=D(0), top=D("sin(pi*x)")),
    dict(k="const", src="none", bc="dirichlet_all", dom="unit"),
    "Classic Laplace problem on the unit square: K = 1, no source, h = 0 on the bottom, left and right sides and "
    "h = sin(pi x) on the top side y = 1.", exact="sin(pi*x)*sinh(pi*y)/sinh(pi)")

add(1, 1, (32, 32), 1, "2*(x*(1 - x) + y*(1 - y))", dict(left=D(0), right=D(0), bottom=D(0), top=D(0)),
    dict(k="const", src="mms", bc="dirichlet_all", dom="unit"),
    "Verification case. On the unit square with unit conductivity, impose the source f(x, y) = 2[x(1 - x) + y(1 - y)] "
    "and homogeneous Dirichlet conditions (h = 0) on all edges.", exact="x*(1 - x)*y*(1 - y)")

add(100, 20, (160, 32), 1, 0, dict(left=D(10), right=D(9), bottom=NOFLOW, top=F(-0.001)),
    dict(k="aniso", src="none", bc="mixed_flux", dom="rect"), ky=0.01,
    text="A thin, strongly layered aquifer section is 100 m long (x) and 20 m thick (y). Horizontal conductivity is "
    "1 m/day, vertical conductivity 0.01 m/day. Rain enters through the top surface y = 20 m at a uniform rate of "
    "1 mm/day; the base y = 0 is impermeable. The heads at x = 0 and x = 100 m are 10 m and 9 m. No internal sources.")

add(120, 120, (32, 32), "where((x > 45) & (x < 75) & (y > 45) & (y < 75), 200, 2)", gauss(-20, 90, 60, 6),
    dict(left=D(30), right=D(30), bottom=D(30), top=D(30)),
    dict(k="inclusion", src="wells", bc="dirichlet_all", dom="rect"),
    "A 120 m square aquifer (K = 2 m/day) contains a buried gravel channel segment, modelled as a square block "
    "45 m < x < 75 m, 45 m < y < 75 m with K = 200 m/day. A well at (90 m, 60 m) pumps 20 m^2/day; spread its "
    "withdrawal as a Gaussian of standard deviation 6 m that integrates to the pumping rate. The head is 30 m on the "
    "whole outer boundary.")

add(2, 1, (64, 32), "where(x < 0.5, 1, where(x < 1.25, 0.1, 3))", 0,
    dict(left=D(1), right=D(0), bottom=D("1 - x/2"), top=NOFLOW),
    dict(k="layered", src="none", bc="dirichlet_noflow", dom="rect"),
    "Three vertical strips fill the rectangle 0 <= x <= 2, 0 <= y <= 1: K = 1 for x < 0.5, K = 0.1 for "
    "0.5 < x < 1.25 and K = 3 for x > 1.25. Without sources, the head is 1 at x = 0 and 0 at x = 2, it decreases "
    "linearly from 1 to 0 along the bottom edge (h = 1 - x/2 on y = 0), and the top edge is no-flow.")

add(60, 30, (64, 32), 25, 0.005, dict(left=NOFLOW, right=NOFLOW, bottom=NOFLOW, top=D(2)),
    dict(k="const", src="recharge", bc="single_dirichlet", dom="rect"),
    "Hi, could you code up a quick steady groundwater model for our test site? It's a rectangle 60 m long (x) and "
    "30 m wide (y), all clean sand, K about 25 m/d. During the wet season it rains 5 mm/d into the whole site. A "
    "ditch along the north side (y = 30 m) keeps the water level at 2.0 m. The other three sides are closed off by "
    "sheet piling, so nothing flows through them. Thanks!")

add(1, 1, (32, 32), 0.5, -0.2, {s: D("1 + 0.5*x") for s in ("left", "right", "bottom", "top")},
    dict(k="const", src="recharge", bc="dirichlet_all", dom="unit"),
    "Evaporation removes water uniformly from a unit-square domain at a rate of 0.2 per unit area (a sink). The "
    "conductivity is 0.5 everywhere. On the boundary the head follows the regional trend h = 1 + 0.5 x.")

add(10, 10, (32, 32), 1, "0.1*sin(pi*x/10)*sin(pi*y/10)", {s: D(0) for s in ("left", "right", "bottom", "top")},
    dict(k="const", src="smooth", bc="dirichlet_all", dom="rect"),
    "On a 10 m by 10 m square with K = 1 m/day, the source term is f = 0.1 sin(pi x / 10) sin(pi y / 10) per day, "
    "positive meaning water is added. Head is zero on the whole perimeter.")

add(100, 50, (64, 32), 4, 0, dict(left=F("where(y < 25, -0.1, 0)"), right=D(20), bottom=NOFLOW, top=NOFLOW),
    dict(k="const", src="none", bc="partial_flux", dom="rect"),
    "A 100 m x 50 m aquifer (K = 4 m/day, no sources). Along its western side x = 0, water flows in at 0.1 m/day "
    "but only on the lower half (0 < y < 25 m); the upper half of that side is impermeable. The eastern side "
    "x = 100 m is at a fixed head of 20 m and the northern and southern sides are no-flow.")

add(1, 1, (32, 32), 3, 0, dict(left=D("5 + 3*y"), right=D(4), bottom=NOFLOW, top=NOFLOW),
    dict(k="const", src="none", bc="dirichlet_noflow", dom="unit"),
    "Unit square, K = 3, no source. Along the left side the head rises linearly from 5 at the bottom corner to 8 at "
    "the top corner. The right side is at head 4. The top and bottom are no-flow.")

add(200, 100, (64, 32), "where(y < 50, 0.5, 10)", 0.0005, dict(left=NOFLOW, right=D(10), bottom=NOFLOW, top=NOFLOW),
    dict(k="layered", src="recharge", bc="single_dirichlet", dom="rect"),
    "A two-layer aquifer occupies 0 <= x <= 200 m, 0 <= y <= 100 m: a lower layer (y < 50 m) with K = 0.5 m/day and "
    "an upper layer (y > 50 m) with K = 10 m/day. Recharge of 0.0005 m/day enters everywhere. The only outlet is "
    "the right side x = 200 m, held at head 10 m; all other sides are no-flow.")

add(1, 1, (32, 32), "1 + x**2 + y", "1 + x*y", {s: D("x*y") for s in ("left", "right", "bottom", "top")},
    dict(k="smooth", src="smooth", bc="dirichlet_all", dom="unit"),
    "Let K(x, y) = 1 + x^2 + y and f(x, y) = 1 + x y on the unit square, and prescribe h = x y on the boundary.")

add(100, 50, (64, 32), "where((x > 50) & (x < 56.25) & (y < 37.5), 0.01, 10)", 0,
    dict(left=D(12), right=D(10), bottom=NOFLOW, top=NOFLOW),
    dict(k="wall", src="none", bc="dirichlet_noflow", dom="rect"),
    "Seepage around a partial cutoff wall. Domain 100 m (x) by 50 m (y), soil K = 10 m/day. A low-permeability "
    "slurry wall (K = 0.01 m/day) occupies 50 m < x < 56.25 m and extends from the bottom y = 0 up to y = 37.5 m, "
    "leaving a gap above it. Upstream head 12 m at x = 0, downstream head 10 m at x = 100 m; top and bottom are "
    "no-flow. No sources.")

add(100, 100, (32, 32), 5, "0.01*exp(-((x - 50)**2 + (y - 50)**2)/200)", {s: D(0) for s in ("left", "right", "bottom", "top")},
    dict(k="const", src="smooth", bc="dirichlet_all", dom="rect"),
    "A recharge mound: in a 100 m square aquifer with K = 5 m/day, recharge is concentrated around the centre as "
    "0.01 exp(-r^2/200) m/day, where r is the distance to the point (50 m, 50 m). The perimeter head is 0.")

add(1, 1, (32, 32), 2, 0, dict(left=D(1), right=D(0), bottom=D(1), top=F("0.3*sin(pi*x)")),
    dict(k="const", src="none", bc="mixed_flux", dom="unit"),
    "On the unit square with K = 2 and no sources, the head is 1 on the left and bottom sides and 0 on the right "
    "side. Water leaves through the top side (y = 1) with an outward Darcy flux of 0.3 sin(pi x).")

add(500, 250, (64, 32), 15, "0.0008 + " + gauss(-100, 300, 125, 15), dict(left=D(30), right=NOFLOW, bottom=NOFLOW, top=NOFLOW),
    dict(k="const", src="wells", bc="single_dirichlet", dom="rect"),
    "Regional model: a 500 m (x) by 250 m (y) aquifer with K = 15 m/day receives 0.8 mm/day of recharge. A "
    "municipal well at (300 m, 125 m) extracts 100 m^2/day (per unit thickness); represent it by a normalised "
    "Gaussian sink with 15 m standard deviation. A river on the west side x = 0 fixes the head at 30 m; the other "
    "three sides are no-flow divides.")


def main():
    out = os.path.join(os.path.dirname(__file__), "..", "data", "problems", "test_hand.jsonl")
    with open(out, "w", newline="\n") as fh:
        for i, d in enumerate(P):
            text = d.pop("prompt")
            p = Problem(pid=f"test_hand-{i:02d}", desc={"handwritten": True}, **d)
            row = p.to_dict()
            row.update(split="test_hand", prompt=text, dataset_version="hand-v1")
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(P)} problems to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
