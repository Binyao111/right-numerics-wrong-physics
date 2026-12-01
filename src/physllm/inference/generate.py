"""Generate solver code with vLLM for a set of problems.

Every model (base, teacher, SFT/RFT adapters) is evaluated through this script with the same prompt
construction, so results are comparable. Output rows: pid, decoding, sample, text, model, n_tokens,
finish_reason (consumed by physllm.evaluation.evaluate).

Example:
    python -m physllm.inference.generate --model $ROOT/models/Qwen3-8B \
        --problems data/problems/test_id.jsonl data/problems/test_ood.jsonl \
        --greedy --n-sampled 5 --out gens.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

from ..dataset.prompts import SYSTEM_PROMPT

# Qwen3 recommended sampling settings (model card); greedy uses temperature 0.
SAMPLING = {
    "nothink": dict(temperature=0.7, top_p=0.8, top_k=20),
    "think": dict(temperature=0.6, top_p=0.95, top_k=20),
}


def load_rows(paths, limit=None):
    rows = []
    for path in paths:
        with open(path) as fh:
            rows += [json.loads(l) for l in fh]
    return rows[:limit] if limit else rows


def fewshot_messages(path: str) -> list[dict]:
    with open(path) as fh:
        shots = [json.loads(l) for l in fh]
    msgs = []
    for s in shots:
        msgs += [{"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["response"]}]
    return msgs


def system_prompt(task: str = "code") -> str:
    if task == "spec":
        from ..dataset.spec import SPEC_SYSTEM_PROMPT
        return SPEC_SYSTEM_PROMPT
    return SYSTEM_PROMPT


def build_prompt(tok, problem_text: str, thinking: bool, shots: list[dict] | None = None, task: str = "code") -> str:
    msgs = [{"role": "system", "content": system_prompt(task)}] + (shots or []) + [{"role": "user", "content": problem_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", help="LoRA adapter directory")
    ap.add_argument("--name", help="label stored in the output rows")
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--fewshot", help="jsonl with prompt/response exemplars")
    ap.add_argument("--task", choices=("code", "spec"), default="code",
                    help="code: write the solver; spec: emit a JSON specification for the programmatic solver")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--n-sampled", type=int, default=0)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=0, help="problems per generate() call (0 = all at once)")
    ap.add_argument("--shard", default="0/1", help="k/n: process problems k, k+n, ... (data parallel)")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = load_rows(a.problems, a.limit)
    k_sh, n_sh = map(int, a.shard.split("/"))
    rows = rows[k_sh::n_sh]
    kw = dict(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, seed=a.seed, enable_prefix_caching=True)
    if a.lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    shots = fewshot_messages(a.fewshot) if a.fewshot else None
    prompts = [build_prompt(tok, r["prompt"], a.thinking, shots, a.task) for r in rows]
    lora = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, a.lora)

    name = a.name or os.path.basename(a.model.rstrip("/")) + (f"+{os.path.basename(a.lora.rstrip('/'))}" if a.lora else "")
    mode = "think" if a.thinking else "nothink"
    runs = []
    if a.greedy:
        runs.append(("greedy", SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens)))
    if a.n_sampled:
        sp = dict(SAMPLING[mode])
        if a.temperature is not None:
            sp["temperature"] = a.temperature
        runs.append(("sampled", SamplingParams(n=a.n_sampled, max_tokens=a.max_tokens, seed=a.seed, **sp)))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {"model": a.model, "lora": a.lora, "thinking": a.thinking, "fewshot": a.fewshot, "task": a.task,
            "max_tokens": a.max_tokens, "prompt_tokens": sum(len(tok.encode(p)) for p in prompts),
            "n_problems": len(rows), "runs": {dec: {"generated_tokens": 0, "params": repr(sp)} for dec, sp in runs}}
    # Rows are appended to <out>.partial chunk by chunk, so a killed job can resume where it stopped.
    part = a.out + ".partial"
    done = set()
    if os.path.exists(part):
        # keep only problems whose rows (all decodings/samples) were fully written; drop a torn last line
        with open(part) as fh:
            good = [json.loads(l) for l in fh if l.endswith("\n")]
        per_pid = int(a.greedy) + a.n_sampled
        cnt = {}
        for g in good:
            cnt[g["pid"]] = cnt.get(g["pid"], 0) + 1
        done = {p for p, c in cnt.items() if c == per_pid}
        with open(part, "w") as fh:
            fh.writelines(json.dumps(g) + "\n" for g in good if g["pid"] in done)
        print(f"resuming: {len(done)} problems already generated", flush=True)
    todo = [i for i, r in enumerate(rows) if r["pid"] not in done]
    chunk = a.chunk or len(todo) or 1
    t0 = time.time()
    with open(part, "a") as fh:
        for c0 in range(0, len(todo), chunk):
            ids = todo[c0:c0 + chunk]
            # All decodings go into one generate() call so greedy and sampled requests share batches.
            all_prompts = [prompts[i] for _ in runs for i in ids]
            all_params = [sp for _, sp in runs for _ in ids]
            outs = llm.generate(all_prompts, all_params, lora_request=lora)
            for j, (dec, sp) in enumerate(runs):
                for i, o in zip(ids, outs[j * len(ids):(j + 1) * len(ids)]):
                    for k, c in enumerate(o.outputs):
                        meta["runs"][dec]["generated_tokens"] += len(c.token_ids)
                        fh.write(json.dumps({"pid": rows[i]["pid"], "decoding": dec, "sample": k, "model": name,
                                             "format": a.task, "text": c.text, "n_tokens": len(c.token_ids),
                                             "finish_reason": c.finish_reason}) + "\n")
            fh.flush()
            print(f"chunk {c0 // chunk + 1}: {c0 + len(ids)}/{len(todo)} problems, {time.time() - t0:.0f}s", flush=True)
    dt = time.time() - t0
    total = sum(v["generated_tokens"] for v in meta["runs"].values())
    meta["seconds"] = dt
    print(f"total {total} tokens in {dt:.0f}s ({total / max(dt, 1e-9):.0f} tok/s; excludes resumed rows)", flush=True)
    os.replace(part, a.out)
    with open(a.out + ".meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    main()
