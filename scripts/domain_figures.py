"""PDE-domain figures.

  fig_domains      conductivity fields, boundary/source layout and reference heads (ID and OOD)
  fig_psgb_pairs   PSGB minimal pairs: original vs edited reference head vs the code-SFT model's head
  fig_convergence  grid convergence of the correct scheme and of mutant schemes (verifier behaviour)

All solves are small (<= 128^2 cells for the gallery). The PSGB panel re-executes the model's
saved generations with the sandbox; it does not run the model.

    python scripts/domain_figures.py --out figures
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physllm.dataset.reference_codes import render  # noqa: E402
from physllm.evaluation.extract import extract_code  # noqa: E402
from physllm.evaluation.sandbox import run_solver  # noqa: E402
from physllm.pde.problem import Problem, eval_expr  # noqa: E402
from physllm.pde.reference_solver import solve_reference, truth  # noqa: E402
from physllm.pde.validation import var_err  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "font.family": "serif",
                     "mathtext.fontset": "cm", "savefig.dpi": 300})
HEAD_CMAP = "viridis"
K_CMAP = "YlOrBr"
BC_STYLE = {"dirichlet": dict(color="#1f4e9c", lw=3.2, ls="-"),
            "noflow": dict(color="#7f7f7f", lw=2.0, ls=(0, (2, 1.5))),
            "flux": dict(color="#d95f02", lw=3.2, ls="-")}


FIELDS = set(Problem.__dataclass_fields__)


def as_problem(d: dict) -> Problem:
    return Problem.from_dict({k: v for k, v in d.items() if k in FIELDS})


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def grid_for(p: Problem, n: int):
    r = p.Ly / p.Lx
    return (n, max(8, int(round(n * r)))) if r <= 1 else (max(8, int(round(n / r))), n)


def head(p: Problem, n: int = 96):
    nx, ny = grid_for(p, n)
    X, Y = p.cell_centers(nx, ny)
    return X, Y, solve_reference(p, nx, ny)


def darcy_velocity(p, X, Y, h):
    dx, dy = p.Lx / h.shape[0], p.Ly / h.shape[1]
    gx, gy = np.gradient(h, dx, dy)
    return -eval_expr(p.kx, X, Y) * gx, -eval_expr(p.ky, X, Y) * gy


def draw_boundaries(ax, p: Problem):
    pad = 0.012 * max(p.Lx, p.Ly)
    seg = {"left": ([-pad, -pad], [0, p.Ly]), "right": ([p.Lx + pad] * 2, [0, p.Ly]),
           "bottom": ([0, p.Lx], [-pad, -pad]), "top": ([0, p.Lx], [p.Ly + pad] * 2)}
    for side, (xs, ys) in seg.items():
        bc = p.bcs[side]
        kind = bc.kind if bc.kind == "dirichlet" else ("noflow" if bc.value.strip() in ("0", "0.0") else "flux")
        ax.plot(xs, ys, solid_capstyle="butt", clip_on=False, **BC_STYLE[kind])


def draw_wells(ax, p: Problem):
    src = (p.desc or {}).get("src", {})
    for w in src.get("wells", []) if isinstance(src, dict) else []:
        inj = w.get("kind") != "pumping"
        ax.plot(w["x"], w["y"], marker="^" if inj else "v", ms=6, mec="k", mew=0.7,
                mfc="#e41a1c" if inj else "#377eb8", ls="none")


def style_axes(ax, p):
    ax.set_xlim(0, p.Lx)
    ax.set_ylim(0, p.Ly)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def inset_cb(fig, ax, im):
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    return cb


def pick(problems, k, src, bc, dom):
    for q in problems:
        f = q["family"]
        if (f["k"], f["src"], f["bc"], f["dom"], f["mode"]) == (k, src, bc, dom, "reference"):
            return as_problem(q)
    raise KeyError((k, src, bc, dom))


def fig_domains(out, data_dir):
    tid = load(os.path.join(data_dir, "test_id.jsonl"))
    tood = load(os.path.join(data_dir, "test_ood.jsonl"))
    byid = {q["pid"]: q for q in tid + tood}
    cases = [("ID", "smooth $K$, wells", pick(tid, "smooth", "wells", "dirichlet_noflow", "unit")),
             ("ID", "inclusion $K$, recharge", pick(tid, "inclusion", "recharge", "mixed_flux", "rect")),
             ("OOD", "inclusion $K$ + wells", as_problem(byid["test_ood-00197"])),
             ("OOD", "layered $K$, 2:1 domain", as_problem(byid["test_ood-00037"]))]
    widths = [c[2].Lx / max(c[2].Lx, c[2].Ly) for c in cases]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.55), gridspec_kw=dict(width_ratios=widths, wspace=0.42,
                                                                        hspace=0.1))
    for ax in axes.ravel():
        ax.set_anchor("N")
    for j, (split, label, p) in enumerate(cases):
        X, Y, h = head(p)
        lk = np.log10(eval_expr(p.kx, X, Y))
        ax = axes[0, j]
        span = max(lk.max() - lk.min(), 0.2)
        im = ax.pcolormesh(X, Y, lk, cmap=K_CMAP, shading="nearest", vmin=lk.min() - 0.05 * span,
                           vmax=lk.min() + 1.05 * span)
        draw_boundaries(ax, p)
        draw_wells(ax, p)
        style_axes(ax, p)
        ax.set_title(f"{label}\n({split})", fontsize=7.5, color="#b2182b" if split == "OOD" else "k")
        inset_cb(fig, ax, im)
        ax = axes[1, j]
        im = ax.pcolormesh(X, Y, h, cmap=HEAD_CMAP, shading="nearest")
        ax.contour(X, Y, h, levels=10, colors="w", linewidths=0.4, alpha=0.7)
        qx, qy = darcy_velocity(p, X, Y, h)
        ax.streamplot(X[:, 0], Y[0, :], qx.T, qy.T, color="k", linewidth=0.45, density=0.7, arrowsize=0.5)
        draw_wells(ax, p)
        style_axes(ax, p)
        inset_cb(fig, ax, im)
    axes[0, 0].text(-0.16, 0.5, "conductivity $\\log_{10} K_x$", transform=axes[0, 0].transAxes, rotation=90, va="center",
                    fontsize=7.5)
    axes[1, 0].text(-0.16, 0.5, "reference head $h$", transform=axes[1, 0].transAxes, rotation=90, va="center",
                    fontsize=7.5)
    handles = [plt.Line2D([], [], **BC_STYLE["dirichlet"], label="fixed head"),
               plt.Line2D([], [], **BC_STYLE["noflow"], label="no flow"),
               plt.Line2D([], [], **BC_STYLE["flux"], label="prescribed flux"),
               plt.Line2D([], [], marker="^", mfc="#e41a1c", mec="k", ls="none", label="injection well"),
               plt.Line2D([], [], marker="v", mfc="#377eb8", mec="k", ls="none", label="pumping well"),
               plt.Line2D([], [], color="k", lw=0.6, label="Darcy streamlines")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.03), handlelength=1.8)
    fig.savefig(os.path.join(out, "fig_domains.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_domains.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


PSGB_CASES = [("psgb-sign-019", "well injects water $\\to$ well extracts water"),
              ("psgb-spatial-003", "head 32 m on the west, 26 m on the east $\\to$ west/east swapped"),
              ("psgb-compose-007", "recharge over the southern half $\\to$ over the northern half")]


def fig_psgb_pairs(out, data_dir, gens_path):
    P = {q["pid"]: as_problem(q) for q in load(os.path.join(data_dir, "psgb.jsonl"))}
    G = {g["pid"]: g for g in load(gens_path)}
    fig, axes = plt.subplots(len(PSGB_CASES), 3, figsize=(5.6, 1.95 * len(PSGB_CASES)),
                             gridspec_kw=dict(wspace=0.08, hspace=0.42))
    for i, (base, edit) in enumerate(PSGB_CASES):
        po, pc = P[base + "-o"], P[base + "-c"]
        nx, ny = pc.base_grid
        to, _ = truth(po, nx, ny)
        tc, _ = truth(pc, nx, ny)
        res = run_solver(extract_code(G[base + "-c"]["text"]), [(nx, ny)])
        assert res["status"] == "ok", res
        hm = res["arrays"][0]
        X, Y = pc.cell_centers(nx, ny)
        lo, hi = min(to.min(), tc.min(), hm.min()), max(to.max(), tc.max(), hm.max())
        titles = ["original problem\nreference", "edited problem\nreference",
                  "edited problem\ncode-SFT model"]
        for j, (h, t) in enumerate(zip((to, tc, hm), titles)):
            ax = axes[i, j]
            im = ax.pcolormesh(X, Y, h, cmap=HEAD_CMAP, shading="nearest", vmin=lo, vmax=hi)
            ax.contour(X, Y, h, levels=np.linspace(lo, hi, 12), colors="w", linewidths=0.4, alpha=0.8)
            draw_boundaries(ax, po if j == 0 else pc)
            style_axes(ax, pc)
            if i == 0:
                ax.set_title(t, fontsize=7.5)
        e_c, e_o = var_err(hm, tc), var_err(hm, to)
        axes[i, 2].text(0.5, -0.06, f"rel. error {e_c:.2f} vs. edited truth\n{e_o:.0e} vs. original truth",
                        transform=axes[i, 2].transAxes, ha="center", va="top", fontsize=6.2, color="#b2182b")
        axes[i, 0].text(-0.08, 0.5, f"({chr(97 + i)})", transform=axes[i, 0].transAxes, ha="right",
                        va="center", fontsize=8)
        fig.text(0.5, axes[i, 0].get_position().y1 + (0.035 if i else 0.075), "edit: " + edit,
                 ha="center", fontsize=7.3)
        cb = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.02, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("$h$ [m]", fontsize=7, labelpad=1)
    fig.savefig(os.path.join(out, "fig_psgb_pairs.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_psgb_pairs.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


CONV_STYLES = [("vector", "correct FV scheme", "k", "o"),
               ("dir_center", "Dirichlet at cell centre", "#d95f02", "s"),
               ("arith", "arithmetic face $K$", "#1b9e77", "^"),
               ("node_grid", "node-grid offset", "#7570b3", "D"),
               ("src_sign", "flipped source sign", "#e7298a", "v")]


def fig_convergence(out, data_dir):
    tid = load(os.path.join(data_dir, "test_id.jsonl"))
    p = as_problem(next(q for q in tid if q["pid"] == "test_id-00064"))
    ns = [8, 16, 32, 64, 128]
    errs = {s: [] for s, *_ in CONV_STYLES}
    for n in ns:
        nx, ny = grid_for(p, n)
        t, _ = truth(p, nx, ny)
        for s, *_ in CONV_STYLES:
            env = {}
            exec(render(p, s), env)  # noqa: S102 - code rendered from our own templates
            errs[s].append(var_err(np.asarray(env["solve"](nx, ny)), t))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for s, lab, c, m in CONV_STYLES:
        ax.loglog(ns, errs[s], marker=m, color=c, label=lab, lw=1.1, ms=4)
    ref = np.array(ns, float)
    ax.loglog(ref, 0.4 * errs["vector"][0] * (ref[0] / ref) ** 2, "k:", lw=0.8, label="slope $-2$")
    ax.loglog(ref, 0.6 * errs["dir_center"][0] * (ref[0] / ref), "k--", lw=0.6, alpha=0.6, label="slope $-1$")
    ax.set_xlabel("cells per side $n$")
    ax.set_ylabel("relative error vs. truth")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.legend(fontsize=6.2, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.grid(alpha=0.3, which="both", lw=0.4)
    fig.savefig(os.path.join(out, "fig_convergence.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_convergence.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    return {s: [float(e) for e in v] for s, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems")
    ap.add_argument("--gens", default="results/runs/psgb_sft_prog2_s0/gens.jsonl", help="code-SFT generations on PSGB")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", default="domains,psgb,convergence")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo = set(a.only.split(","))
    if "domains" in todo:
        fig_domains(a.out, a.data)
    if "psgb" in todo:
        fig_psgb_pairs(a.out, a.data, a.gens)
    if "convergence" in todo:
        print(json.dumps(fig_convergence(a.out, a.data), indent=1))


if __name__ == "__main__":
    main()
