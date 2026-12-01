"""Write results/numbers.tex from results/tables.json and results/verifier_ablation/table.json.

Every number in the paper sources is read through \\N{key}; a missing key renders as a red [pending] marker.

    python scripts/analysis.py && python scripts/make_numbers.py
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "numbers.tex")

# E1/E3 rows: short key -> list of table labels (several labels = seeds, reported as mean and sd)
ROWS = {
    "cZ": ["8B code 0-shot"], "cF": ["8B code 2-shot"], "sZ": ["8B spec 0-shot"], "sF": ["8B spec 2-shot"],
    "cT": ["8B code SFT s0", "8B code SFT s1", "8B code SFT s2"],
    "sT": ["8B spec SFT s0", "8B spec SFT s1", "8B spec SFT s2"],
    "or": ["oracle spec"], "QcZ": ["32B code 0-shot"], "QcF": ["32B code 2-shot"], "QsF": ["32B spec 2-shot"],
    "cC": ["8B code SFT cf-aug"], "cP": ["8B code SFT para-aug"],
}
# E3 closed models: short prefix -> (table name, api tag prefix)
API = {"L": ("GPT-6 Luna", "luna"), "G": ("Gemini 3.8 Flash", "flash"), "H": ("Claude Haiku", "haiku"),
       "S": ("GPT-6.2 Sol", "sol")}
for _p, (_name, _m) in API.items():
    ROWS.update({f"{_p}cZ": [f"{_name} code 0-shot"], f"{_p}cF": [f"{_name} code 2-shot"],
                 f"{_p}sF": [f"{_name} spec 2-shot"]})
SPLITS = {"id": "test_id", "ood": "test_ood", "hand": "test_hand", "pid": "para_id", "pood": "para_ood"}
PSGB_RUNS = {"cF": ["psgb_base_fewshot_robust"], "sF": ["psgb_base_spec_fewshot"],
             "cT": ["psgb_sft_prog2_s0", "psgb_sft_prog2_s1", "psgb_sft_prog2_s2"],
             "sT": ["psgb_sft_spec_s0", "psgb_sft_spec_s1", "psgb_sft_spec_s2"],
             "QcF": ["psgb_q32b_fewshot_robust"], "QsF": ["psgb_q32b_spec_fewshot"],
             "Cn50": ["psgb_sft_corrupt_num50"], "Cs50": ["psgb_sft_corrupt_spec50"],
             "Cn50dc": ["psgb_sft_corrupt_num50_dir_center"], "Cs50ss": ["psgb_sft_corrupt_spec50_src_sign"],
             "cC": ["psgb_sft_cfaug"], "cP": ["psgb_sft_paraaug"], "cTz": ["psgb_sft_prog2_s0"]}
for _p, (_name, _m) in API.items():
    PSGB_RUNS[f"{_p}cF"] = [f"../api/{_m}_code2_psgb"]
    PSGB_RUNS[f"{_p}sF"] = [f"../api/{_m}_spec2_psgb"]
# systematic-corruption sweep (seed 0) and 3-seed aggregates of the key 50% arms
for _l in (10, 25, 75, 100):
    PSGB_RUNS[f"Cn{_l}dc"] = [f"psgb_sft_corrupt_num{_l}_dir_center"]
    PSGB_RUNS[f"Cs{_l}ss"] = [f"psgb_sft_corrupt_spec{_l}_src_sign"]
for _k, _r in (("Cn50", "num50"), ("Cs50", "spec50"), ("Cn50dc", "num50_dir_center"), ("Cs50ss", "spec50_src_sign")):
    PSGB_RUNS[_k + "x3"] = [f"psgb_sft_corrupt_{_r}"] + [f"psgb_sft_corrupt_{_r}_s{s}" for s in (1, 2)]
# E4 labels (see analysis.E4) of the three seeds of each key 50% arm
E4_SEEDS = {"num50": ["num50", "num50_s1", "num50_s2"], "spec50": ["spec50", "spec50_s1", "spec50_s2"],
            "num50dircenter": ["num50dircenter", "num50_dir_center_s1", "num50_dir_center_s2"],
            "spec50srcsign": ["spec50srcsign", "spec50_src_sign_s1", "spec50_src_sign_s2"]}
# sign transition (results/sign_transition.json): short key -> PSGB runs
SIGN_RUNS = {"cF": ["psgb_base_fewshot_robust"], "sF": ["psgb_base_spec_fewshot"],
             "cT": ["psgb_sft_prog2_s0", "psgb_sft_prog2_s1", "psgb_sft_prog2_s2"],
             "sT": ["psgb_sft_spec_s0", "psgb_sft_spec_s1", "psgb_sft_spec_s2"],
             "QcF": ["psgb_q32b_fewshot_robust"], "QsF": ["psgb_q32b_spec_fewshot"],
             "Cs50ss": ["psgb_sft_corrupt_spec50_src_sign"], "cC": ["psgb_sft_cfaug"], "cP": ["psgb_sft_paraaug"]}
PSGB_CATS = ["sign", "flux", "bctype", "units", "spatial", "math", "compose", "all"]


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def agg(vals, nd=1):
    """one value -> '73.5'; several seeds -> '99.7{\\scriptsize$\\pm$0.3}'"""
    if len(vals) == 1:
        return pct(vals[0], nd)
    return f"{100 * np.mean(vals):.{nd}f}{{\\scriptsize$\\pm${100 * np.std(vals, ddof=1):.{nd}f}}}"


def main():
    with open(os.path.join(ROOT, "results", "tables.json")) as fh:
        T = json.load(fh)
    with open(os.path.join(ROOT, "results", "verifier_ablation", "table.json")) as fh:
        V = json.load(fh)
    defs = {}

    for key, labels in ROWS.items():
        ents = [T["E1"][l] for l in labels if l in T["E1"]]
        if not ents:
            continue
        for sk, s in SPLITS.items():
            es = [e[s] for e in ents if s in e]
            if not es:
                continue
            defs[f"{key}.{sk}"] = agg([e["pass"] for e in es])
            defs[f"{key}.{sk}.spec"] = agg([e["spec_all"] for e in es], 0)
            if "crash" in es[0]:
                defs[f"{key}.{sk}.crash"] = agg([e["crash"] for e in es], 0)
            defs[f"{key}.{sk}.n"] = str(es[0]["n"])
            if len(es) == 1:
                lo, hi = es[0]["ci"]
                defs[f"{key}.{sk}.ci"] = f"{pct(lo, 0)}--{pct(hi, 0)}"
            toks = [e["tokens"] for e in es if e.get("tokens")]
            if toks:
                defs[f"{key}.{sk}.tok"] = f"{np.mean(toks):.0f}"
            f = es[0]["fails"]
            for fk in ("no_spec", "grounding_only", "numerics_only", "grounding+numerics", "grounding",
                       "format_no_spec", "format_invalid_json", "format_invalid_spec"):
                defs[f"{key}.{sk}.f.{fk.replace('+', 'N').replace('_', '')}"] = str(f.get(fk, 0))
        if len(ents) > 1:
            defs[f"{key}.seeds"] = str(len(ents))

    for key, runs in PSGB_RUNS.items():
        ms = [T["E2"][r] for r in runs if r in T.get("E2", {}) and T["E2"][r]]
        if not ms:
            continue
        for c in PSGB_CATS:
            for m in ("SI", "CC", "acc_o", "acc_i", "acc_c", "ignored", "crash", "fxor", "fmtfail",
                      "SIseen", "SIunseen", "CCseen", "CCunseen"):
                vals = [x[c][m] for x in ms if c in x and m in x[c]]
                if vals:
                    defs[f"P.{key}.{c}.{m.replace('_', '')}"] = agg(vals, 0)

    # API cost: USD per 100 problems and per solved problem on test-ID + test-OOD
    AC = T.get("api_cost", {})
    for _p, (_name, _m) in API.items():
        for sfx, setting in (("cZ", "code0"), ("cF", "code2"), ("sF", "spec2")):
            c = AC.get(f"{_m}_{setting}", {})
            e1 = T["E1"].get(f"{_name} {dict(cZ='code 0-shot', cF='code 2-shot', sF='spec 2-shot')[sfx]}", {})
            usd = sum(c.get(s, {}).get("usd", 0) for s in ("test_id", "test_ood"))
            calls = sum(c.get(s, {}).get("calls", 0) for s in ("test_id", "test_ood"))
            solved = sum(e1[s]["pass"] * e1[s]["n"] for s in ("test_id", "test_ood") if s in e1)
            if calls:
                defs[f"{_p}{sfx}.usd100"] = f"{100 * usd / calls:.2f}"
            if solved:
                defs[f"{_p}{sfx}.usdsolved"] = f"{1000 * usd / solved:.1f}"
    defs["API.total"] = f"{sum(d['usd'] for v in AC.values() for d in v.values()):.0f}"

    for lvl, ent in T.get("E4", {}).items():
        for sk in ("id", "ood", "hand", "pid", "pood"):
            e = ent.get(SPLITS[sk])
            if e:
                defs[f"E4.{lvl}.{sk}"] = pct(e["pass"])
                for fk, v in e["fails"].items():
                    defs[f"E4.{lvl}.{sk}.f.{fk.replace('+', 'N').replace('_', '')}"] = str(v)

    for name, labels in E4_SEEDS.items():
        ents = [T.get("E4", {}).get(l) for l in labels]
        if all(ents):
            for sk in ("id", "ood", "hand", "pid", "pood"):
                es = [e.get(SPLITS[sk]) for e in ents]
                if all(es):
                    defs[f"E4x3.{name}.{sk}"] = agg([e["pass"] for e in es])

    sp = os.path.join(ROOT, "results", "sign_transition.json")
    if os.path.exists(sp):
        with open(sp) as fh:
            S = json.load(fh)
        for key, runs in SIGN_RUNS.items():
            cs = [S[r]["cf"] for r in runs if r in S and S[r]["cf"].get("n")]
            if not cs:
                continue
            n = sum(c["n"] for c in cs)
            pp = sum(v for c in cs for k, v in c.items() if k.endswith("pred=+1/+1"))
            defs[f"ST.{key}.n"] = str(round(n / len(cs)))
            defs[f"ST.{key}.unparsed"] = str(round(sum(c.get("unparsed", 0) for c in cs) / len(cs)))
            defs[f"ST.{key}.same"] = pct(sum(c["same_pred_sign"] for c in cs) / n, 0)
            defs[f"ST.{key}.pp"] = pct(pp / n, 0)
            defs[f"ST.{key}.both"] = pct(sum(c["both_correct"] for c in cs) / n, 0)
        if "_train_source_sign" in S:
            tr = S["_train_source_sign"]
            defs["ST.train.neg"] = tr.get("-1", 0) and str(tr["-1"])
            defs["ST.train.pos"] = str(tr.get("1", 0))
            defs["ST.train.zero"] = str(tr.get("0", 0))

    pp_ = os.path.join(ROOT, "data", "problems", "psgb.jsonl")
    if os.path.exists(pp_):  # PSGB items whose phrasing is held out of the counterfactual training pairs
        import sys
        sys.path.insert(0, os.path.join(ROOT, "src"))
        from physllm.dataset.psgb import heldout_flags, heldout_templates
        held, items = heldout_templates(), {}
        with open(pp_) as fh:
            for line in fh:
                r = json.loads(line)
                items.setdefault(r["pid"].rsplit("-", 1)[0], []).append(r)
        fl = [heldout_flags(sorted(v, key=lambda r: "oic".index(r["desc"]["psgb"]["variant"])), held)
              for v in items.values()]
        defs["CF.ccunseen"] = str(sum(f["cc_unseen"] for f in fl))
        defs["CF.siunseen"] = str(sum(f["si_unseen"] for f in fl))

    # paired McNemar (exact binomial) on PSGB SI/CC: code SFT -> paraphrase-aug -> counterfactual-aug (seed 0)
    rd = os.path.join(ROOT, "results", "runs")

    def _psgb(run):
        p = os.path.join(rd, run, "eval", "results.jsonl")
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            return {r["pid"]: bool(r.get("numerical_pass")) for r in map(json.loads, fh)}
    PZ, PP, PC = _psgb("psgb_sft_prog2_s0"), _psgb("psgb_sft_paraaug"), _psgb("psgb_sft_cfaug")
    if PZ and PP and PC:
        from scipy.stats import binomtest
        base = sorted({p.rsplit("-", 1)[0] for p in PC})
        for m, v in (("SI", "i"), ("CC", "c")):
            for tag, X, Y in (("TP", PZ, PP), ("PC", PP, PC)):
                x = [X[b + "-o"] and X[b + "-" + v] for b in base]
                y = [Y[b + "-o"] and Y[b + "-" + v] for b in base]
                lo, hi = sum(a and not b for a, b in zip(x, y)), sum(b and not a for a, b in zip(x, y))
                pv = binomtest(lo, lo + hi).pvalue
                defs[f"MC.{tag}.{m}.lost"], defs[f"MC.{tag}.{m}.gained"] = str(lo), str(hi)
                defs[f"MC.{tag}.{m}.p"] = f"={pv:.2g}" if pv >= 1e-3 else r"<10^{%d}" % int(np.ceil(np.log10(pv)))

    tp = os.path.join(ROOT, "results", "train_tokens.json")
    if os.path.exists(tp):
        with open(tp) as fh:
            TT = json.load(fh)
        for k in ("code_sft", "spec_sft"):
            defs[f"TT.{k.split('_')[0]}.resp"] = f"{TT[k]['resp_tok_total_seen'] / 1e6:.2f}"
            defs[f"TT.{k.split('_')[0]}.prompt"] = f"{TT[k]['prompt_tok_total_seen'] / 1e6:.2f}"
        defs["TT.ratio"] = f"{TT['code_sft']['resp_tok_total_seen'] / TT['spec_sft']['resp_tok_total_seen']:.1f}"

    sd = os.path.join(ROOT, "results", "corrupt_stats")
    if os.path.isdir(sd):
        for fn in sorted(os.listdir(sd)):
            with open(os.path.join(sd, fn)) as fh:
                st = json.load(fh)
            lvl = f"{st['type']}{st['level']}"
            defs[f"C.{lvl}.n"] = str(st["corrupted"])
            defs[f"C.{lvl}.err"] = f"{st['median_err_var']:.2g}"
            for ck, v in st["by_corruption"].items():
                defs[f"C.{lvl}.{ck.replace('_', '')}"] = str(v)

    for run, ent in T.get("repair", {}).items():
        short = run.replace("../api/", "api").replace("repair_", "").replace("_", "")
        for rnd, se in ent.items():
            for sk in ("id", "ood"):
                e = se.get(SPLITS[sk])
                if e:
                    defs[f"R.{short}.{rnd}.{sk}"] = pct(e["pass"])
                    if e.get("tokens"):
                        defs[f"R.{short}.{rnd}.{sk}.tok"] = f"{e['tokens']:.0f}"

    for key, m in T.get("paired", {}).items():
        pair, split = key.split(".")
        sk = {v: k for k, v in SPLITS.items()}[split]
        defs[f"M.{pair}.{sk}.a"] = str(m["a_only"])
        defs[f"M.{pair}.{sk}.b"] = str(m["b_only"])
        p = m["p"]
        if p >= 0.01:
            defs[f"M.{pair}.{sk}.p"] = f"{p:.2f}"
        elif p > 0:
            mant, ex = f"{p:.0e}".split("e")
            defs[f"M.{pair}.{sk}.p"] = f"${mant}{{\\times}}10^{{{int(ex)}}}$"
        else:
            defs[f"M.{pair}.{sk}.p"] = "$<10^{-300}$"

    names = {"Execution only": "exec", "Fixed tolerance, e_64 <= 1e-2": "fix2", "Fixed tolerance, e_64 <= 1e-3": "fix3",
             "Single grid, e_64 <= 10 s_64": "one10", "Single grid, e_64 <= 1.5 s_64": "one15",
             "Two grids, e_k <= 10 s_k": "two10", "Convergence order only": "order",
             "Two grids + convergence (ours)": "ours"}
    for row in V["table"]:
        k = names.get(row["rule"]) or {"Reference-operator residual": "res", "Boundary residual": "bc",
                                       "Global mass balance": "mass"}.get(row["rule"].split(" (")[0])
        if not k:
            continue
        defs[f"V.{k}.fr"] = str(row["false_reject"])
        defs[f"V.{k}.fa"] = str(row["false_accept"])
        defs[f"V.{k}.frr"] = pct(row["fr_rate"])
        defs[f"V.{k}.far"] = pct(row["fa_rate"])
    defs["V.ncorrect"] = str(V["table"][0]["n_correct"])
    defs["V.nmutant"] = str(V["table"][0]["n_mutant"])

    with open(OUT, "w", newline="\n") as fh:
        fh.write("% generated by scripts/make_numbers.py -- do not edit\n")
        for k in sorted(defs):
            fh.write(f"\\expandafter\\def\\csname N@{k}\\endcsname{{{defs[k]}}}\n")
    print(f"{len(defs)} numbers -> {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
