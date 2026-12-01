"""Execute-and-repair baseline with truth-free feedback.

For each problem the model's answer is executed in the sandbox and checked *without* any reference solution:
  * no code / syntax / policy / import / runtime errors, timeouts, wrong shape, non-finite values; and
  * a self-convergence test: solve() is run on grids n, 2n, 4n; fine solutions are restricted to the coarser grid by
    2x2 block averaging and the observed order p = log2(|R h_2n - h_n| / |R h_4n - h_2n|) is computed.
    A consistent second-order scheme gives p ~ 2; p < `--min-order` is reported back to the model.
If a check fails, the feedback is appended as a new user turn and the model answers again (greedy), up to `--rounds`
repair rounds. Every round's current answer is written as decoding "round<r>" so the strict verifier can score
pass@1 after each round. The verifier's reference solution is never shown to the model.

    python -m physllm.inference.repair --model $ROOT/models/Qwen3-8B --problems test_id.jsonl test_ood.jsonl \
        --fewshot data/fewshot.jsonl --prior runs/base_fewshot/gens.jsonl --rounds 3 --out runs/repair_fewshot/gens.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from ..dataset.prompts import SYSTEM_PROMPT
from ..evaluation.evaluate import load_problems
from ..evaluation.extract import extract_code
from ..evaluation.sandbox import run_solver
from .generate import fewshot_messages, load_rows

_P: dict = {}
_MIN_ORDER = 1.5


def _init(paths, min_order):
    global _P, _MIN_ORDER
    _P, _MIN_ORDER = load_problems(paths), min_order


def _restrict(h):
    nx, ny = h.shape
    return h.reshape(nx // 2, 2, ny // 2, 2).mean(axis=(1, 3))


def self_check(args) -> dict:
    """Truth-free check of one answer. Returns dict(ok, kind, feedback, order)."""
    pid, text = args
    p = _P[pid]
    code = extract_code(text)
    if code is None:
        return {"ok": False, "kind": "no_code",
                "feedback": "Your answer did not contain a complete ```python``` code block defining solve(nx, ny). "
                            "Please provide the complete, corrected code."}
    nx, ny = p.base_grid
    grids = [(nx, ny), (2 * nx, 2 * ny), (4 * nx, 4 * ny)]
    res = run_solver(code, grids, timeout=90.0)
    if res["status"] != "ok":
        err = res.get("error", "")
        tb = "\n".join(res.get("traceback_tail", []))
        return {"ok": False, "kind": res["status"],
                "feedback": f"Running your code failed ({res['status']}): {err}\n{tb}".strip()
                            + "\nPlease fix the problem and provide the complete corrected code."}
    hs = res["arrays"]
    for h, (gx, gy) in zip(hs, grids):
        if h.shape != (gx, gy):
            return {"ok": False, "kind": "bad_shape",
                    "feedback": f"solve({gx}, {gy}) returned an array of shape {h.shape}; expected ({gx}, {gy}). "
                                "Please provide the complete corrected code."}
        if not np.all(np.isfinite(h)):
            return {"ok": False, "kind": "nonfinite",
                    "feedback": f"solve({gx}, {gy}) returned non-finite values (NaN or inf). "
                                "Please provide the complete corrected code."}
    d1 = float(np.sqrt(np.mean((_restrict(hs[1]) - hs[0]) ** 2)))
    d2 = float(np.sqrt(np.mean((_restrict(hs[2]) - hs[1]) ** 2)))
    scale = max(float(np.ptp(hs[2])), 1e-12)
    if d1 <= 1e-9 * scale:
        return {"ok": True, "kind": "ok", "order": None}
    order = math.log2(d1 / d2) if d2 > 0 else float("inf")
    if order >= _MIN_ORDER:
        return {"ok": True, "kind": "ok", "order": order}
    return {"ok": False, "kind": "low_order", "order": order,
            "feedback": (f"Self-convergence test: running solve on grids {grids[0]}, {grids[1]} and {grids[2]} and "
                         f"comparing successive refinements (2x2 block averages of the finer grid), the differences "
                         f"{d1:.3e} and {d2:.3e} decrease with observed order {order:.2f}. A consistent second-order "
                         "scheme should show an order close to 2. Please re-check the discretisation against the "
                         "problem statement and the required conventions, and provide the complete corrected code.")}


def history_content(text: str) -> str:
    code = extract_code(text)
    if code is not None:
        return f"```python\n{code}```"
    return text if len(text) <= 4000 else text[:4000] + "\n[... truncated ...]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="repair")
    ap.add_argument("--fewshot")
    ap.add_argument("--prior", help="greedy gens of the same model/prompt reused as round 0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--min-order", type=float, default=1.5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = load_rows(a.problems)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, gpu_memory_utilization=0.9,
              seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    shots = fewshot_messages(a.fewshot) if a.fewshot else []
    conv = {r["pid"]: [{"role": "system", "content": SYSTEM_PROMPT}] + shots + [{"role": "user", "content": r["prompt"]}]
            for r in rows}
    cur = {}       # pid -> latest answer text
    ntok = {r["pid"]: 0 for r in rows}

    def ask(pids):
        prompts = [tok.apply_chat_template(conv[p], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for p in pids]
        lens = [len(tok(s, add_special_tokens=False).input_ids) for s in prompts]
        params = [SamplingParams(temperature=0.0, max_tokens=max(16, min(a.max_tokens, a.max_model_len - n - 8)))
                  for n in lens]
        for p, o in zip(pids, llm.generate(prompts, params)):
            cur[p] = o.outputs[0].text
            ntok[p] += len(o.outputs[0].token_ids)

    t0 = time.time()
    if a.prior:
        with open(a.prior) as fh:
            for line in fh:
                g = json.loads(line)
                if g["decoding"] == "greedy" and g["pid"] in conv:
                    cur[g["pid"]] = g["text"]
                    ntok[g["pid"]] += g["n_tokens"]
    missing = [r["pid"] for r in rows if r["pid"] not in cur]
    if missing:
        ask(missing)
    log = {r["pid"]: [] for r in rows}
    out_rows = []
    active = [r["pid"] for r in rows]
    with Pool(a.workers, initializer=_init, initargs=(a.problems, a.min_order)) as pool:
        for rnd in range(a.rounds + 1):
            for p in conv:
                out_rows.append({"pid": p, "decoding": f"round{rnd}", "sample": 0, "model": a.name, "text": cur[p],
                                 "n_tokens": ntok[p], "finish_reason": "stop"})
            if rnd == a.rounds:
                break
            checks = pool.map(self_check, [(p, cur[p]) for p in active], chunksize=1)
            nxt = []
            for p, c in zip(active, checks):
                log[p].append({"round": rnd, "kind": c["kind"], "order": c.get("order")})
                if not c["ok"]:
                    conv[p] += [{"role": "assistant", "content": history_content(cur[p])},
                                {"role": "user", "content": c["feedback"]}]
                    nxt.append(p)
            print(f"round {rnd}: {len(active) - len(nxt)}/{len(active)} accepted by self-check; "
                  f"{time.time() - t0:.0f}s", flush=True)
            active = nxt
            if not active:
                for r2 in range(rnd + 1, a.rounds + 1):
                    for p in conv:
                        out_rows.append({"pid": p, "decoding": f"round{r2}", "sample": 0, "model": a.name,
                                         "text": cur[p], "n_tokens": ntok[p], "finish_reason": "stop"})
                break
            ask(active)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".part", "w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")
    os.replace(a.out + ".part", a.out)
    with open(a.out + ".meta.json", "w") as fh:
        json.dump({"model": a.model, "fewshot": a.fewshot, "prior": a.prior, "rounds": a.rounds,
                   "min_order": a.min_order, "seconds": time.time() - t0, "generated_tokens": sum(ntok.values()),
                   "self_check_log": log}, fh, indent=1)


if __name__ == "__main__":
    main()
