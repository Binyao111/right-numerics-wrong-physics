"""Pipeline, PSGB and corrupted-target figures, regenerated from results/tables.json (cheap; runs on a CPU).

    python scripts/make_figures.py --tables results/tables.json --out figures

Figures whose runs are not yet in tables.json are skipped, so the script can be rerun as evaluations finish.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GEN, VER, TRN, SPEC = "#e8f0fb", "#fdf1e3", "#e9f6ea", "#f3e8fb"


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def fig_pipeline(out, name="fig_pipeline",
                 sft_label="SFT targets: verified solvers or gold specs (E1);\n5\u201350% corrupted (E4)", sft_x=44.5,
                 header_label="header \u2192 spec:\ngrounding vs. numerics"):
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fc, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333",
                                    lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.2, linespacing=1.2,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, text=None, color="#333333", dy=1.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=color))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=6.3, color=color)

    box(0.5, 13, 14.5, 11, "Problem generator\n5 family axes\n+ salience filter", GEN)
    box(19, 13, 14.5, 11, "Natural-language\nprompt\n(ID / OOD / para\n/ hand / PSGB)", GEN)
    box(38, 13, 13, 11, "Qwen3-8B\n0-shot / 2-shot /\nLoRA SFT", TRN)
    box(56, 24, 16, 9, "Direct generation:\nPython FV solver", GEN)
    box(56, 3, 16, 10, "Structured parsing:\nJSON spec \u2192\nverified FV solver", SPEC)
    box(77, 13, 12, 11, "Convergence\nverifier\n(2 grids,\nerror + order)", VER)
    box(92, 13, 7.5, 11, "pass@1\nSI / CC", VER, bold=True)
    arrow(15.7, 18.5, 18.3, 18.5)
    arrow(33.7, 18.5, 37.3, 18.5)
    arrow(51.7, 20.5, 55.3, 27.5)
    ax.text(51.8, 26.0, "code", ha="right", va="center", fontsize=6.3, color="#333333")
    arrow(51.7, 16.5, 55.3, 9.0)
    ax.text(51.8, 11.0, "JSON", ha="right", va="center", fontsize=6.3, color="#333333")
    arrow(72.7, 27.5, 76.3, 21.0)
    arrow(72.7, 8.0, 76.3, 16.0)
    arrow(89.7, 18.5, 91.3, 18.5)
    ax.text(64, 21.3, header_label, ha="center", va="top", fontsize=6.0,
            color="#6a3d9a", linespacing=1.15)
    ax.text(sft_x, 33.5, sft_label, ha="center", va="top", fontsize=6.0, color="#2a7a2a", linespacing=1.15)
    save(fig, out, name)


CATS = ["sign", "flux", "bctype", "units", "spatial", "math", "compose"]
CAT_LAB = ["Sign", "Flux", "BC type", "Units", "Spatial", "Math", "Compose"]


def fig_psgb(tab, out):
    """Grouped bars of SI and CC per category for the main PSGB rows."""
    rows = [(k, lab) for k, lab in (("cF", "8B code 2-shot"), ("sF", "8B spec 2-shot"), ("cT", "8B code SFT"),
                                    ("sT", "8B spec SFT"), ("QcF", "32B code 2-shot"), ("QsF", "32B spec 2-shot"))
            if k in tab]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    w = 0.8 / len(rows)
    cmap = plt.get_cmap("tab10")
    for ax, met in zip(axes, ("SI", "CC")):
        for j, (k, lab) in enumerate(rows):
            vals = [100 * tab[k][c][met] if c in tab[k] else 0 for c in CATS]
            ax.bar([i + (j - (len(rows) - 1) / 2) * w for i in range(len(CATS))], vals, w, label=lab, color=cmap(j))
        ax.set_xticks(range(len(CATS)))
        ax.set_xticklabels(CAT_LAB, rotation=30, ha="right")
        ax.set_title({"SI": "Semantic invariance (o and i pass)", "CC": "Counterfactual correctness (o and c pass)"}[met])
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("%")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    save(fig, out, "fig_psgb")


def fig_corrupt(e4, out):
    """Top: pass@1 vs. mixed corrupted fraction on paraphrased OOD and hand-written problems (test-ID/OOD stay flat
    and are reported in the text). Bottom, once the sweep exists: pass@1 vs. the fraction of targets carrying one
    systematic error (0% = code SFT seed 0)."""
    if not e4:
        return
    arms = (("dircenter", "num", "centred Dirichlet value", "#1f77b4"), ("srcsign", "spec", "flipped source sign", "#d62728"))
    sweep = any(f"{k}10{t}" in e4 for t, k, *_ in arms)
    rows = 2 if sweep else 1
    fig, axes = plt.subplots(rows, 2, figsize=(3.3, 1.8 * rows), sharey=True, squeeze=False)
    for ax, (split, title) in zip(axes[0], (("para_ood", "mixed: paraphrased OOD"), ("test_hand", "mixed: hand-written"))):
        for kind, lab, col in (("num", "numerical", "#1f77b4"), ("spec", "specification", "#d62728")):
            pts = [(0, e4["0"][split])] if split in e4.get("0", {}) else []
            pts += [(lvl, e4[f"{kind}{lvl}"][split]) for lvl in (5, 10, 25, 50)
                    if split in e4.get(f"{kind}{lvl}", {})]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "o-", ms=3, color=col, label=lab)
        if not sweep:
            for key, col in (("num50dircenter", "#1f77b4"), ("spec50srcsign", "#d62728")):
                if split in e4.get(key, {}):
                    ax.plot([50], [e4[key][split]], "s", ms=5, mfc="none", color=col)
        ax.set_title(title, fontsize=7)
        ax.set_xticks([0, 10, 25, 50])
        ax.set_xlabel("corrupted (%)", fontsize=7)
    axes[0][0].legend(frameon=False, loc="lower left", fontsize=6)
    if sweep:
        for ax, (split, title) in zip(axes[1], (("test_id", "systematic: test-ID"), ("test_ood", "systematic: test-OOD"))):
            for tag, kind, lab, col in arms:
                pts = [(0, e4["0"][split])] if split in e4.get("0", {}) else []
                pts += [(lvl, e4[f"{kind}{lvl}{tag}"][split]) for lvl in (10, 25, 50, 75, 100)
                        if split in e4.get(f"{kind}{lvl}{tag}", {})]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, "s-", ms=3, mfc="none", color=col, label=lab)
            ax.set_title(title, fontsize=7)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlabel("systematic error (%)", fontsize=7)
        axes[1][0].legend(frameon=False, loc="best", fontsize=6)
    for ax in axes.flat:
        ax.set_ylim(-3, 103)
        ax.tick_params(labelsize=7)
    for r in axes:
        r[0].set_ylabel("strict pass@1 (%)", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    save(fig, out, "fig_corrupt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables.json")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_pipeline(a.out)
    fig_pipeline(a.out, name="fig_pipeline_wide",
                 sft_label="SFT targets: verified solvers or gold specs;\n5\u2013100% corrupted in the ablation", sft_x=30,
                 header_label="header \u2192 spec:\nphysics vs. numerics")
    if os.path.exists(a.tables):
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from make_numbers import PSGB_RUNS
        with open(a.tables) as fh:
            t = json.load(fh)
        e2 = t.get("E2", {})
        psgb = {}
        for key, runs in PSGB_RUNS.items():
            ms = [e2[r] for r in runs if e2.get(r)]
            if ms:  # mean over seeds
                psgb[key] = {c: {m: sum(x[c][m] for x in ms) / len(ms) for m in ("SI", "CC")}
                             for c in ms[0] if all(c in x for x in ms)}
        fig_psgb(psgb, a.out)
        e4 = {lvl: {s: 100 * e["pass"] for s, e in ent.items() if e} for lvl, ent in t.get("E4", {}).items()}
        fig_corrupt(e4 if len(e4) > 1 else {}, a.out)


if __name__ == "__main__":
    main()
