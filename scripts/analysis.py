"""Build the evaluation tables (E1-E4) from the per-problem verification results in results/runs/<run>/<eval>/.

    PHYSLLM_REMOTE=host:/path/runs python scripts/analysis.py --fetch   # scp missing artifacts into results/runs/
    python scripts/analysis.py             # write results/tables.json and print the tables

Cheap: reads stored per-problem verification results only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physllm.dataset.psgb import heldout_flags, heldout_templates  # noqa: E402

HELD = heldout_templates()

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOCAL = os.path.join(ROOT, "results", "runs")
REMOTE = os.environ.get("PHYSLLM_REMOTE", "")

# (label, original-test run, eval dir, paraphrase run) -- eval_g where the run was rescored with --grounding
E1 = [
    ("8B code 0-shot", "base_nothink", "eval", "para_base_nothink", "eval"),
    ("8B code 2-shot", "base_fewshot_robust", "eval", "base_fewshot_robust_para", "eval"),
    ("8B spec 0-shot", "base_spec_zeroshot", "eval", "base_spec_zeroshot_para", "eval"),
    ("8B spec 2-shot", "base_spec_fewshot", "eval", "base_spec_fewshot_para", "eval"),
    ("8B code SFT s0", "sft_prog2", "eval_g", "para_sft_prog2", "eval_g"),
    ("8B code SFT s1", "sft_prog2_s1", "eval_g", None, None),
    ("8B code SFT s2", "sft_prog2_s2", "eval_g", None, None),
    ("8B spec SFT s0", "sft_spec_s0", "eval", "sft_spec_s0_para", "eval"),
    ("8B spec SFT s1", "sft_spec_s1", "eval", "sft_spec_s1_para", "eval"),
    ("8B spec SFT s2", "sft_spec_s2", "eval", "sft_spec_s2_para", "eval"),
    ("oracle spec", "oracle_spec", "eval", "oracle_spec_para", "eval"),
    ("32B code 0-shot", "teacher_q32b", "eval_g", None, None),
    ("32B code 2-shot", "q32b_fewshot_robust", "eval", "q32b_fewshot_robust_para", "eval"),
    ("32B spec 2-shot", "q32b_spec_fewshot", "eval", "q32b_spec_fewshot_para", "eval"),
    # training intervention (same 4000 rows / 250 steps as code SFT): 504 PSGB-style minimal pairs replace 504 problems
    ("8B code SFT cf-aug", "sft_cfaug", "eval", "sft_cfaug_para", "eval"),
    ("8B code SFT para-aug", "sft_paraaug", "eval", "sft_paraaug_para", "eval"),
]
# E3 closed models: generations verified under results/api/<tag>/ (run name "../api/<tag>")
API_MODELS = {"luna": "GPT-6 Luna", "flash": "Gemini 3.8 Flash", "haiku": "Claude Haiku", "sol": "GPT-6.2 Sol"}
for _m, _name in API_MODELS.items():
    E1 += [(f"{_name} code 0-shot", f"../api/{_m}_code0", "eval", None, None),
           (f"{_name} code 2-shot", f"../api/{_m}_code2", "eval", f"../api/{_m}_code2_para", "eval"),
           (f"{_name} spec 2-shot", f"../api/{_m}_spec2", "eval", f"../api/{_m}_spec2_para", "eval")]
E4 = [(k, l, f"sft_corrupt_{k}{l}") for k in ("num", "spec") for l in (5, 10, 25, 50)]
# coherent controls: 50% corruption with a single systematic error instead of a mixture
E4 += [("num", "50dircenter", "sft_corrupt_num50_dir_center"), ("spec", "50srcsign", "sft_corrupt_spec50_src_sign")]
# ratio sweep of the two systematic errors (0% = code SFT, 50% = the coherent controls above)
E4 += [(k, f"{l}{tag}", f"sft_corrupt_{k}{l}_{only}") for k, only, tag in
       (("num", "dir_center", "dircenter"), ("spec", "src_sign", "srcsign")) for l in (10, 25, 75, 100)]
# training seeds 1, 2 of the key 50% arms (same data as seed 0)
E4 += [(k, f"{l}_s{s}", f"sft_corrupt_{k}{l}_s{s}") for k, l in (("num", "50"), ("spec", "50"),
       ("num", "50_dir_center"), ("spec", "50_src_sign")) for s in (1, 2)]
# hand-set results that live in a separate run (older runs evaluated test_hand on its own)
HAND = {"8B code SFT s0": ("hand_sft", "eval_g")}
PSGB = ["psgb_base_fewshot_robust", "psgb_base_spec_fewshot", "psgb_sft_prog2_s0", "psgb_sft_prog2_s1",
        "psgb_sft_prog2_s2", "psgb_sft_spec_s0", "psgb_sft_spec_s1", "psgb_sft_spec_s2",
        "psgb_q32b_fewshot_robust", "psgb_q32b_spec_fewshot", "psgb_sft_corrupt_num50", "psgb_sft_corrupt_spec50",
        "psgb_sft_corrupt_num50_dir_center", "psgb_sft_corrupt_spec50_src_sign", "psgb_sft_cfaug", "psgb_sft_paraaug"]
PSGB += ["psgb_" + r for *_, r in E4[10:]]  # sweep and seed arms
PSGB += [f"../api/{m}_{s}_psgb" for m in API_MODELS for s in ("code2", "spec2")]


def all_runs():
    out = set()
    for _, r, e, rp, ep in E1:
        out.add((r, e))
        if rp:
            out.add((rp, ep))
    out |= set(HAND.values())
    for *_, r in E4:
        out.add((r, "eval"))
        out.add((r + "_para", "eval"))
    for r in PSGB:
        out.add((r, "eval"))
        out.add((r, "eval_swap"))
    for r in REPAIR:
        out.add((r, "eval"))
    for r in API_REPAIR:
        for k in (1, 2, 3):
            out.add((r, f"eval_round{k}"))
    return sorted(out)


def fetch():
    if not REMOTE:
        raise SystemExit("set PHYSLLM_REMOTE=host:/path/runs")
    for run, ev in all_runs():
        d = os.path.join(LOCAL, run, ev)
        if os.path.exists(os.path.join(d, "results.jsonl")):
            continue
        os.makedirs(d, exist_ok=True)
        r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{REMOTE}/{run}/{ev}/summary.json",
                            f"{REMOTE}/{run}/{ev}/results.jsonl", d + "/"], capture_output=True, text=True)
        print(run, ev, "ok" if r.returncode == 0 else "missing")
        if r.returncode:
            for f in ("summary.json", "results.jsonl"):
                if os.path.exists(os.path.join(d, f)):
                    os.remove(os.path.join(d, f))
            try:
                os.removedirs(d)
            except OSError:
                pass


def results(run, ev="eval", decoding="greedy"):
    path = os.path.join(LOCAL, run, ev, "results.jsonl")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        rows = [json.loads(l) for l in fh]
    return [r for r in rows if r.get("decoding", decoding) == decoding and r.get("sample", 0) == 0]


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def split_stats(rows, split):
    rs = [r for r in rows if r["split"] == split]
    n = len(rs)
    if not n:
        return None
    k = sum(bool(r["numerical_pass"]) for r in rs)
    spec = [r for r in rs if "spec_acc" in r]
    toks = [r["n_tokens"] for r in rs if "n_tokens" in r]
    fails = defaultdict(int)
    for r in rs:
        if r["numerical_pass"]:
            continue
        if "spec_acc" not in r:
            fails["no_spec"] += 1
            if r.get("format") == "spec":  # output-format failure of a JSON answer, not a grounding failure
                fails["format_" + str(r.get("status"))] += 1
        elif r["spec_acc"]["all"]:
            fails["numerics_only"] += 1
        else:
            o = r.get("own_numerics_ok")
            fails["grounding_only" if o else "grounding+numerics" if o is False else "grounding"] += 1
    return {"n": n, "pass": k / n, "ci": wilson(k, n), "spec_all": sum(r["spec_acc"]["all"] for r in spec) / n,
            "crash": sum(not r["exec_ok"] for r in rs) / n,
            "spec_parsed": len(spec) / n, "tokens": float(np.mean(toks)) if toks else None, "fails": dict(fails)}


def mcnemar(a, b):
    """exact McNemar on paired booleans dicts pid->pass; returns (b_only, a_only, p)."""
    common = sorted(set(a) & set(b))
    x = sum(a[p] and not b[p] for p in common)
    y = sum(b[p] and not a[p] for p in common)
    pv = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return {"n": len(common), "a_only": x, "b_only": y, "p": pv}


def e1_table():
    out = {}
    for label, run, ev, prun, pev in E1:
        rows = results(run, ev)
        if rows is None:
            continue
        ent = {s: split_stats(rows, s) for s in ("test_id", "test_ood", "test_hand")}
        if label in HAND and (hrows := results(*HAND[label])):
            ent["test_hand"] = split_stats(hrows, "test_hand")
        prow = results(prun, pev) if prun else None
        if prow:
            ent["para_id"] = split_stats(prow, "test_id_para") or split_stats(prow, "test_id")
            ent["para_ood"] = split_stats(prow, "test_ood_para") or split_stats(prow, "test_ood")
        out[label] = {k: v for k, v in ent.items() if v}
    return out


def pass_map(label, split):
    """pid -> strict pass for one E1 row and split (paraphrase splits keep the original pids)."""
    ent = {l: (r, e, rp, ep) for l, r, e, rp, ep in E1}.get(label)
    if ent is None:
        return None
    run, ev, prun, pev = ent
    if split.startswith("para_"):
        if not prun:
            return None
        rows, want = results(prun, pev), {"para_id": ("test_id_para", "test_id"), "para_ood": ("test_ood_para", "test_ood")}[split]
    elif split == "test_hand" and label in HAND:
        rows, want = results(*HAND[label]), (split,)
    else:
        rows, want = results(run, ev), (split,)
    if not rows:
        return None
    m = {r["pid"]: bool(r["numerical_pass"]) for r in rows if r["split"] in want}
    return m or None


# paired comparisons (row a vs row b, identical problems): short keys follow scripts/make_numbers.py
PAIRS = [("cF", "sF", "8B code 2-shot", "8B spec 2-shot"), ("cZ", "sZ", "8B code 0-shot", "8B spec 0-shot"),
         ("cF", "cT", "8B code 2-shot", "8B code SFT s0"), ("sF", "sT", "8B spec 2-shot", "8B spec SFT s0"),
         ("cT", "sT", "8B code SFT s0", "8B spec SFT s0"), ("QcF", "QsF", "32B code 2-shot", "32B spec 2-shot"),
         ("cF", "QcF", "8B code 2-shot", "32B code 2-shot"), ("sF", "QsF", "8B spec 2-shot", "32B spec 2-shot")]


def paired_tests():
    out = {}
    for ka, kb, la, lb in PAIRS:
        for s in ("test_id", "test_ood", "test_hand", "para_id", "para_ood"):
            a, b = pass_map(la, s), pass_map(lb, s)
            if a and b:
                out[f"{ka}-{kb}.{s}"] = mcnemar(a, b)
    # E4: every corrupted arm against level 0 (code-SFT seed 0) on identical problems
    for k, l, run in E4:
        for s in ("test_id", "test_ood", "test_hand", "para_id", "para_ood"):
            a = pass_map("8B code SFT s0", s)
            if s.startswith("para_"):
                rows, want = results(run + "_para"), {"para_id": ("test_id_para", "test_id"),
                                                      "para_ood": ("test_ood_para", "test_ood")}[s]
            else:
                rows, want = results(run), (s,)
            b = {r["pid"]: bool(r["numerical_pass"]) for r in rows or [] if r["split"] in want}
            if a and b:
                out[f"E0-E{k}{l}.{s}"] = mcnemar(a, b)
    return out


def psgb_metrics(run):
    rows = results(run)
    if rows is None:
        return None
    with open(os.path.join(ROOT, "data", "problems", "psgb.jsonl")) as fh:
        meta = {r["pid"]: r["desc"]["psgb"] for r in map(json.loads, fh)}
    P = {r["pid"]: bool(r["numerical_pass"]) for r in rows}
    X = {r["pid"]: bool(r["exec_ok"]) for r in rows}
    # JSON answers that are missing, unparseable or not a valid specification: an output-format failure
    FMT = {r["pid"]: r.get("format") == "spec" and r.get("status") in ("no_spec", "invalid_json", "invalid_spec")
           for r in rows}
    F = {r["pid"]: bool(r["spec_acc"]["f"]) for r in rows if "spec_acc" in r}
    swap = {r["pid"]: bool(r["numerical_pass"]) for r in (results(run, "eval_swap") or [])}
    bases, rowsof = defaultdict(dict), defaultdict(list)
    for pid, m in meta.items():
        bases[(m["cat"], m["base"])][pid[-1]] = pid
        rowsof[m["base"]].append({"desc": {"psgb": m}})
    per = defaultdict(lambda: defaultdict(list))
    for (cat, b), v in bases.items():
        hf = heldout_flags(sorted(rowsof[b], key=lambda r: "oic".index(r["desc"]["psgb"]["variant"])), HELD)
        po, pi, pc = (P.get(v[x], False) for x in "oic")
        for c in (cat, "all"):
            per[c]["acc_o"].append(po)
            per[c]["acc_i"].append(pi)
            per[c]["acc_c"].append(pc)
            per[c]["SI"].append(po and pi)
            per[c]["CC"].append(po and pc)
            # share of the three answers that crash or return no usable field (a coding, not a grounding, failure)
            per[c]["crash"].append(np.mean([not X.get(v[x], False) for x in "oic"]))
            per[c]["fmtfail"].append(np.mean([FMT.get(v[x], False) for x in "oic"]))
            # phrasing never used by the counterfactual/paraphrase training pairs vs phrasing that was
            per[c]["SIunseen" if hf["si_unseen"] else "SIseen"].append(po and pi)
            per[c]["CCunseen" if hf["cc_unseen"] else "CCseen"].append(po and pc)
            if cat == "sign" and c == cat:
                so, sc = (F.get(v[x]) for x in "oc")
                if so is not None and sc is not None:
                    # source term right in exactly one of o/c: the sign word was ignored
                    per[c]["fxor"].append(so != sc)
            if swap:
                # answer to the counterfactual prompt passes the ORIGINAL problem: the edit was ignored
                per[c]["ignored"].append(swap.get(v["c"], False))
    return {c: {k: float(np.mean(x)) for k, x in d.items()} | {"n": len(d["SI"])} |
            {f"n_{k}": len(x) for k, x in d.items() if k.endswith("seen")} for c, d in per.items()}


def e4_table():
    out = {}
    def para(ent, prow):
        if prow:
            ent["para_id"] = split_stats(prow, "test_id_para") or split_stats(prow, "test_id")
            ent["para_ood"] = split_stats(prow, "test_ood_para") or split_stats(prow, "test_ood")
        return {k: v for k, v in ent.items() if v}

    base = results("sft_prog2", "eval_g")
    if base:
        ent = {s: split_stats(base, s) for s in ("test_id", "test_ood")}
        ent["test_hand"] = split_stats(results(*HAND["8B code SFT s0"]) or [], "test_hand")
        out["0"] = para(ent, results("para_sft_prog2", "eval_g"))
    for k, l, run in E4:
        rows = results(run)
        if rows:
            out[f"{k}{l}"] = para({s: split_stats(rows, s) for s in ("test_id", "test_ood", "test_hand")},
                                  results(run + "_para"))
    return out


REPAIR = ["repair_fewshot_robust"]
API_REPAIR = [f"../api/{m}_code2" for m in API_MODELS]


def api_cost():
    """USD and calls per tag (and per repair round) from results/api/ledger.jsonl."""
    path = os.path.join(ROOT, "results", "api", "ledger.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("pilot") or str(e.get("tag", "")).startswith("pilot"):
                continue
            key = e["tag"] + (f".{e['round']}" if e.get("round") else "")
            split = e["pid"].rsplit("-", 1)[0] if e.get("pid") else "?"
            d = out.setdefault(key, {}).setdefault(split, {"usd": 0.0, "calls": 0, "out_tok": 0})
            d["usd"] += e.get("cost", 0.0)
            d["calls"] += 1
            d["out_tok"] += e.get("out", 0)
    return out


def repair_table():
    """pass@1 after each execute-and-repair round (n_tokens are cumulative over the conversation)."""
    out = {}
    for run in REPAIR + API_REPAIR:
        ent = {}
        for rnd in range(4):
            rows = results(run, decoding=f"round{rnd}")
            if not rows and run in API_REPAIR:
                rows = results(run, "eval" if rnd == 0 else f"eval_round{rnd}", decoding="greedy" if rnd == 0
                               else f"round{rnd}")
            if rows:
                ent[f"r{rnd}"] = {s: split_stats(rows, s) for s in ("test_id", "test_ood")}
        if ent:
            out[run] = ent
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    tables = {"E1": e1_table(), "E4": e4_table(), "E2": {r: psgb_metrics(r) for r in PSGB if results(r)},
              "paired": paired_tests(), "repair": repair_table(), "api_cost": api_cost()}
    with open(os.path.join(ROOT, "results", "tables.json"), "w") as fh:
        json.dump(tables, fh, indent=1)
    for label, ent in tables["E1"].items():
        cells = []
        for s in ("test_id", "test_ood", "test_hand", "para_id", "para_ood"):
            e = ent.get(s)
            cells.append(f"{s}={100 * e['pass']:.1f}(spec {100 * e['spec_all']:.0f}, tok {e['tokens'] or 0:.0f})"
                         if e else f"{s}=--")
        print(f"{label:18s}", " ".join(cells))
    for k, ent in tables["E4"].items():
        print("E4", k, {s: round(100 * e["pass"], 1) for s, e in ent.items() if e},
              {s: e["fails"] for s, e in ent.items() if e})
    for r, ent in tables["repair"].items():
        print("repair", r, {k: {s: round(100 * e["pass"], 1) for s, e in v.items() if e} for k, v in ent.items()})
    for r, m in tables["E2"].items():
        print("E2", r, {c: (round(100 * v["SI"]), round(100 * v["CC"])) for c, v in m.items()})


if __name__ == "__main__":
    main()
