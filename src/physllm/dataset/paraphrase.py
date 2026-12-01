"""Paraphrased problem statements for the prompt-robustness experiment.

The template renderer (prompts.py) has a limited phrasing vocabulary, and the SFT data uses the same renderer,
so the main test sets cannot tell whether a fine-tuned model parses physics or memorises templates. This module
rewrites problem statements with an LLM and keeps a rewrite only if it is provably/plausibly faithful:

  stage para   (GPU) paraphraser model writes N candidates per problem, each in a different style
  stage judge  (GPU) judge model (thinking mode) decides SAME / DIFFERENT for every candidate that passed the
               mechanical check below
  stage select (CPU) keeps, per problem, the first candidate that (a) contains every number of the original
               statement and every formula string (K, f, boundary expressions) verbatim up to whitespace, and
               (b) was judged SAME. Problems without such a candidate are dropped (reported in the stats).

The problem spec (pid, coefficients, BCs) is unchanged, so evaluation truth and verification are identical; only
the `prompt` field differs. Output rows also store `orig_prompt` and `para_style`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import zlib

STYLES = [
    "a concise technical specification written as a bulleted list",
    "an informal message from a colleague asking for help with a groundwater model",
    "a textbook exercise, written in full sentences",
    "a short project brief from a hydrogeology consulting firm",
    "a plain description that starts with the boundary conditions and mentions the governing equation last",
]

PARA_INSTR = """Rewrite the following problem statement as {style}.

Strict rules:
- Keep the exact same mathematical problem: domain, conductivity, sources/wells, and every boundary condition (which side, type, value, and flow direction or sign).
- Copy every number exactly as written, and copy every formula character-for-character (you may only change surrounding words).
- Do not add assumptions, hints about numerical methods, or code. Do not drop any information.
- Change the wording and sentence order substantially.
Output only the rewritten statement, nothing else.

Problem statement:
{text}"""

JUDGE_INSTR = """Two descriptions of a 2D steady Darcy flow problem follow. Decide whether they specify exactly the same mathematical problem: the same domain size, the same conductivity field, the same source term (including wells, their rates and signs), and on every one of the four sides the same boundary condition type, value or formula, and flow direction/sign. Wording, order, and units text may differ.

Description A:
{a}

Description B:
{b}

Check each item carefully. End your answer with exactly one line: VERDICT: SAME or VERDICT: DIFFERENT"""

NUM_RE = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])")
NEG_RE = re.compile(r"(?<![\w).])-\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])")


def _load(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            rows += [json.loads(l) for l in fh]
    return rows


def _formulas(desc) -> list[str]:
    out = []
    k, s = desc["k"], desc["src"]
    out += [k[f] for f in ("expr", "kx", "ky") if isinstance(k.get(f), str)]
    if isinstance(s.get("expr"), str):
        out.append(s["expr"])
    for d in desc["bcs"].values():
        if isinstance(d.get("expr"), str):
            out.append(d["expr"].lstrip("-") if d.get("inflow_profile") else d["expr"])
    return out


def mechanical_ok(orig: str, para: str, desc) -> tuple[bool, str]:
    """Every number token of the original and every formula string must survive (whitespace-insensitive)."""
    squash = lambda t: re.sub(r"\s+", "", t)
    sp = squash(para)
    for f in _formulas(desc):
        if squash(f) not in sp:
            return False, f"formula missing: {f[:60]}"
    have = set(NUM_RE.findall(para))
    miss = sorted(set(NUM_RE.findall(orig)) - have)
    if miss:
        return False, f"numbers missing: {miss[:5]}"
    miss = sorted(set(NEG_RE.findall(orig)) - set(NEG_RE.findall(para)))
    if miss:
        return False, f"negative numbers missing: {miss[:5]}"
    return True, ""


def _clean(text: str) -> str:
    text = text.split("</think>")[-1].strip()
    text = re.sub(r"^```\w*\n|\n```$", "", text).strip()
    return re.sub(r"^(Rewritten( problem)? statement|Problem statement)\s*:\s*", "", text, flags=re.I).strip()


def _verdict(text: str) -> str | None:
    m = re.findall(r"VERDICT:\s*\**\s*(SAME|DIFFERENT)", text.split("</think>")[-1])
    return m[-1] if m else None


def _llm(model, tp, max_len):
    from vllm import LLM
    return LLM(model=model, tensor_parallel_size=tp, max_model_len=max_len, gpu_memory_utilization=0.90,
               enable_prefix_caching=True, seed=0)


def stage_para(a):
    from vllm import SamplingParams
    rows = _load(a.problems)
    llm = _llm(a.model, a.tp, 8192)
    tok = llm.get_tokenizer()
    prompts, keys = [], []
    for r in rows:
        h = zlib.crc32(r["pid"].encode())
        for c in range(a.n_cand):
            style = STYLES[(h + c) % len(STYLES)]
            msg = [{"role": "user", "content": PARA_INSTR.format(style=style, text=r["prompt"])}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            keys.append((r["pid"], c, style))
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=3072, seed=0)
    outs = llm.generate(prompts, sp)
    with open(a.out, "w") as fh:
        for (pid, c, style), o in zip(keys, outs):
            fh.write(json.dumps({"pid": pid, "cand": c, "style": style, "text": _clean(o.outputs[0].text),
                                 "finish_reason": o.outputs[0].finish_reason}) + "\n")


def stage_judge(a):
    from vllm import SamplingParams
    rows = {r["pid"]: r for r in _load(a.problems)}
    queue = {}
    for c in sorted(_load([a.cands]), key=lambda c: c["cand"]):
        r = rows.get(c["pid"])
        if r and c["finish_reason"] == "stop" and mechanical_ok(r["prompt"], c["text"], r["desc"])[0]:
            queue.setdefault(c["pid"], []).append(c)
    llm = _llm(a.model, a.tp, 12288)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=6144)
    # Round k judges the k-th mechanically valid candidate of every problem that has no SAME verdict yet.
    with open(a.out, "w") as fh:
        for rnd in range(a.n_cand):
            todo = [q[rnd] for q in queue.values() if len(q) > rnd]
            if not todo:
                break
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": JUDGE_INSTR.format(a=rows[c["pid"]]["prompt"], b=c["text"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True) for c in todo]
            outs = llm.generate(prompts, sp)
            for c, o in zip(todo, outs):
                t = o.outputs[0].text
                v = _verdict(t)
                fh.write(json.dumps({"pid": c["pid"], "cand": c["cand"], "verdict": v, "round": rnd,
                                     "n_tokens": len(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason,
                                     "rationale": t.split("</think>")[-1].strip()[-600:]}) + "\n")
                if v == "SAME":
                    queue.pop(c["pid"])
            fh.flush()
            print(f"judge round {rnd}: {len(todo)} judged, {len(queue)} problems still without SAME", flush=True)


def stage_select(a):
    rows = _load(a.problems)
    cands = {}
    for c in _load([a.cands]):
        cands.setdefault(c["pid"], []).append(c)
    verdict = {(j["pid"], j["cand"]): j["verdict"] for j in _load([a.judge])}
    stats = {"problems": len(rows), "candidates": 0, "mechanical_fail": 0, "truncated": 0, "judged_same": 0,
             "judged_different": 0, "judge_unparsed": 0, "kept": 0, "fail_reasons": {}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        for r in rows:
            chosen = None
            for c in sorted(cands.get(r["pid"], []), key=lambda c: c["cand"]):
                stats["candidates"] += 1
                if c["finish_reason"] != "stop":
                    stats["truncated"] += 1
                    continue
                ok, why = mechanical_ok(r["prompt"], c["text"], r["desc"])
                if not ok:
                    stats["mechanical_fail"] += 1
                    key = why.split(":")[0]
                    stats["fail_reasons"][key] = stats["fail_reasons"].get(key, 0) + 1
                    continue
                v = verdict.get((r["pid"], c["cand"]))
                stats[{"SAME": "judged_same", "DIFFERENT": "judged_different"}.get(v, "judge_unparsed")] += 1
                if v == "SAME" and chosen is None:
                    chosen = c
            if chosen:
                stats["kept"] += 1
                out = dict(r, orig_prompt=r["prompt"], prompt=chosen["text"], para_style=chosen["style"])
                fh.write(json.dumps(out) + "\n")
    with open(a.out + ".stats.json", "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["para", "judge", "select"])
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--model")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--n-cand", type=int, default=3)
    ap.add_argument("--cands", help="candidates jsonl (judge/select)")
    ap.add_argument("--judge", help="judge jsonl (select)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"para": stage_para, "judge": stage_judge, "select": stage_select}[a.stage](a)


if __name__ == "__main__":
    main()
