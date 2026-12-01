"""Budget-forced continuation of thinking-mode generations (audit of the thinking baseline).

The original thinking runs capped *total* output at 16,384 tokens; most greedy traces were cut off inside
<think> and therefore contain no final answer. This script continues the stored greedy traces instead of
regenerating them:

  1. if the trace already finished (`stop`), it is kept unchanged;
  2. if reasoning is still open, it is continued (greedy) until the thinking budget `--think-budget` is
     reached or the model closes </think> itself;
  3. if reasoning is still open at the budget, the Qwen3 early-exit phrase is appended and </think> is forced;
  4. the final answer is then generated with up to `--answer-tokens` new tokens (also used to finish answers
     that were truncated after </think>).

With `--think-budget 16384` this is pure budget forcing at the original cap; larger budgets give the model more
reasoning first. Output rows have the same schema as physllm.inference.generate (plus a `budget` record).

    python -m physllm.inference.budget_think --model $ROOT/models/Qwen3-8B --problems test_id.jsonl test_ood.jsonl \
        --prior runs/base_think/gens.jsonl --think-budget 24576 --out runs/think_b24k/gens.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .generate import build_prompt, load_rows

# Early-exit phrase from the Qwen3 technical report (thinking budget), followed by the closing tag.
FORCE = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
         "directly now.\n</think>\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--prior", required=True, help="thinking-mode gens.jsonl to continue (greedy rows are used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="qwen3-8b-think-budget")
    ap.add_argument("--think-budget", type=int, default=16384)
    ap.add_argument("--answer-tokens", type=int, default=6144)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    probs = {r["pid"]: r for r in load_rows(a.problems)}
    k_sh, n_sh = map(int, a.shard.split("/"))
    with open(a.prior) as fh:
        prior = [json.loads(l) for l in fh]
    prior = sorted((g for g in prior if g["decoding"] == "greedy" and g["pid"] in probs), key=lambda g: g["pid"])
    prior = prior[k_sh::n_sh]

    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0,
              enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731

    st = []
    for g in prior:
        prompt = build_prompt(tok, probs[g["pid"]]["prompt"], thinking=True)
        st.append(dict(pid=g["pid"], prompt=prompt, p_len=ntok(prompt), text=g["text"], think_tokens=g["n_tokens"],
                       answer_tokens=0, forced=False, prior_finish=g["finish_reason"], finish=g["finish_reason"],
                       continued=0))

    def room(s):
        return a.max_model_len - s["p_len"] - ntok(s["text"]) - 16

    t0 = time.time()
    # Phase 1: continue open reasoning up to the thinking budget; stop as soon as the model closes </think>.
    todo = [s for s in st if s["prior_finish"] == "length" and "</think>" not in s["text"]
            and s["think_tokens"] < a.think_budget]
    if todo:
        params = [SamplingParams(temperature=0.0, max_tokens=max(1, min(a.think_budget - s["think_tokens"],
                                                                     room(s) - a.answer_tokens)),
                                 stop=["</think>"], include_stop_str_in_output=True) for s in todo]
        outs = llm.generate([s["prompt"] + s["text"] for s in todo], params)
        for s, o in zip(todo, outs):
            c = o.outputs[0]
            s["text"] += c.text
            s["think_tokens"] += len(c.token_ids)
            s["continued"] += len(c.token_ids)
        print(f"phase 1: continued {len(todo)} traces in {time.time() - t0:.0f}s", flush=True)
    # Phase 2: force </think> where reasoning is still open, then generate (or finish) the answer.
    todo = []
    for s in st:
        if s["prior_finish"] == "stop" and not s["continued"]:
            continue
        if "</think>" not in s["text"]:
            s["text"] += FORCE
            s["forced"] = True
        elif s["text"].rstrip().endswith("</think>"):
            s["text"] = s["text"].rstrip() + "\n\n"
        todo.append(s)
    if todo:
        params = [SamplingParams(temperature=0.0, max_tokens=max(1, min(a.answer_tokens, room(s)))) for s in todo]
        outs = llm.generate([s["prompt"] + s["text"] for s in todo], params)
        for s, o in zip(todo, outs):
            c = o.outputs[0]
            s["text"] += c.text
            s["answer_tokens"] += len(c.token_ids)
            s["finish"] = c.finish_reason
        print(f"phase 2: answered {len(todo)} traces, total {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".part", "w") as fh:
        for s in st:
            fh.write(json.dumps({"pid": s["pid"], "decoding": "greedy", "sample": 0, "model": a.name, "text": s["text"],
                                 "n_tokens": s["think_tokens"] + s["answer_tokens"], "finish_reason": s["finish"],
                                 "budget": {k: s[k] for k in ("think_tokens", "answer_tokens", "forced", "continued",
                                                              "prior_finish")}}) + "\n")
    os.replace(a.out + ".part", a.out)
    with open(a.out + ".meta.json", "w") as fh:
        json.dump({"model": a.model, "prior": a.prior, "think_budget": a.think_budget, "answer_tokens": a.answer_tokens,
                   "max_model_len": a.max_model_len, "n": len(st), "forced": sum(s["forced"] for s in st),
                   "seconds": time.time() - t0}, fh, indent=1)


if __name__ == "__main__":
    main()
