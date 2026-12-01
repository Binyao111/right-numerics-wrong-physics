"""Closed-model API baselines (E3) with a hard spend cap.

Generation only: every answer is written as a generation row (pid, decoding, sample, text, model, n_tokens,
finish_reason) and verified with physllm.evaluation.evaluate exactly like the open models.
Prompts are the ones used for the open models: the same system prompt (code or JSON spec), the same robust
2-shot exemplars, the same problem text. One greedy-equivalent sample per problem (temperature 0 where the
API accepts it; provider-default reasoning settings otherwise, recorded in meta).

Spend control: every call is logged to results/api/ledger.jsonl with its billed cost (input/output tokens x the
list prices in configs/api_models.json, output tokens include reasoning/thinking tokens). Before each call the
harness checks spent + worst-case cost of the call (estimated input + max_tokens output) <= --cap and stops otherwise.
Completed (tag, pid, decoding) rows are cached, so reruns never pay twice.

    python scripts/api_baselines.py models                              # list provider model IDs (check config)
    python scripts/api_baselines.py gen --model haiku --setting code2 --sets id ood --limit 20 --tag pilot
    python scripts/api_baselines.py repair --model haiku --setting code2 --sets id ood --round 1
        # needs results/api/haiku_code2/feedback_round0.jsonl from scripts/self_check_feedback.py
    python scripts/api_baselines.py spent
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physllm.dataset.prompts import SYSTEM_PROMPT  # noqa: E402
from physllm.dataset.spec import SPEC_SYSTEM_PROMPT  # noqa: E402
from physllm.inference.generate import fewshot_messages  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONFIG = os.path.join(ROOT, "configs", "api_models.json")
OUT = os.path.join(ROOT, "results", "api")
LEDGER = os.path.join(OUT, "ledger.jsonl")
SETS = {"id": "data/problems/test_id.jsonl", "ood": "data/problems/test_ood.jsonl",
        "id_para": "data/problems/test_id_para.jsonl", "ood_para": "data/problems/test_ood_para.jsonl",
        "hand": "data/problems/test_hand.jsonl", "psgb": "data/problems/psgb.jsonl"}
SETTINGS = {"code0": ("code", None), "code2": ("code", "data/fewshot_robust_code.jsonl"),
            "spec0": ("spec", None), "spec2": ("spec", "data/fewshot_robust_spec.jsonl")}
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def key(provider):
    k = os.environ.get(KEYS[provider])
    if not k and os.name == "nt":  # user-scope variable set after this shell started
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, KEYS[provider])[0]
        except OSError:
            k = None
    if not k:
        raise SystemExit(f"{KEYS[provider]} is not set")
    return k


def post(url, headers, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504, 529) and attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            raise


def get(url, headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.loads(r.read())


def call(cfg, system, msgs, max_tokens):
    """Return (text, in_tokens, out_tokens, finish_reason, raw_usage)."""
    prov, model = cfg["provider"], cfg["model"]
    extra = cfg.get("params", {})
    if prov == "openai":
        body = {"model": model, "messages": [{"role": "system", "content": system}] + msgs,
                "max_completion_tokens": max_tokens, **extra}
        r = post("https://api.openai.com/v1/chat/completions", {"authorization": f"Bearer {key(prov)}"}, body)
        u = r.get("usage", {})
        ch = r["choices"][0]
        return ch["message"].get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), \
            ch.get("finish_reason"), u
    if prov == "anthropic":
        body = {"model": model, "system": system, "messages": msgs, "max_tokens": max_tokens, **extra}
        r = post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": key(prov), "anthropic-version": "2023-06-01"}, body)
        u = r.get("usage", {})
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        return text, u.get("input_tokens", 0), u.get("output_tokens", 0), r.get("stop_reason"), u
    if prov == "gemini":
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in msgs]
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": {"maxOutputTokens": max_tokens, **extra}}
        r = post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                 {"x-goog-api-key": key(prov)}, body)
        u = r.get("usageMetadata", {})
        cand = (r.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        out = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        return text, u.get("promptTokenCount", 0), out, cand.get("finishReason"), u
    raise ValueError(prov)


@contextlib.contextmanager
def ledger_lock(timeout=60):
    """Cross-process lock: appends from concurrent runs can otherwise overwrite each other on Windows."""
    path, t0 = LEDGER + ".lock", time.time()
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > timeout:  # stale lock left by a killed run
                os.remove(path)
                t0 = time.time()
            time.sleep(0.005)
    try:
        yield
    finally:
        os.close(fd)
        os.remove(path)


def spent():
    if not os.path.exists(LEDGER):
        return 0.0
    with open(LEDGER) as fh:
        return sum(json.loads(l)["cost"] for l in fh if l.strip())


def cost(cfg, n_in, n_out):
    return (n_in * cfg["in"] + n_out * cfg["out"]) / 1e6


def load(paths):
    rows = []
    for p in paths:
        with open(os.path.join(ROOT, p)) as fh:
            rows += [json.loads(l) for l in fh]
    return rows


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


class Runner:
    def __init__(self, a):
        with open(CONFIG) as fh:
            self.cfg = json.load(fh)["models"][a.model]
        self.a = a
        self.task, shots = SETTINGS[a.setting]
        self.system = SPEC_SYSTEM_PROMPT if self.task == "spec" else SYSTEM_PROMPT
        self.shots = fewshot_messages(os.path.join(ROOT, shots)) if shots else []
        self.dir = os.path.join(OUT, a.tag or f"{a.model}_{a.setting}")
        if not getattr(a, "dry_run", False):
            os.makedirs(self.dir, exist_ok=True)
        self.gens = os.path.join(self.dir, "gens.jsonl")
        self.spent = spent()
        self.errors = 0
        self.lock = threading.Lock()
        self.inflight = 0.0  # worst-case cost of requests in flight, counted against the cap

    def ask(self, pid, decoding, msgs):
        a, cfg = self.a, self.cfg
        n_in_est = sum(len(m["content"]) for m in msgs + [{"content": self.system}]) // 3
        worst = cost(cfg, n_in_est, a.max_tokens)
        with self.lock:
            if self.spent + self.inflight + worst > a.cap:
                raise SystemExit(f"cap: spent ${self.spent:.2f} + in flight ${self.inflight:.2f} + worst-case "
                                 f"${worst:.3f} > ${a.cap:.2f}; stopping")
            self.inflight += worst
        t0 = time.time()
        err = None
        try:
            text, n_in, n_out, fin, usage = call(cfg, self.system, msgs, a.max_tokens)
        except RuntimeError as e:
            text, n_in, n_out, fin, usage = "", 0, 0, f"error: {e}", {}
            err = e
        c = cost(cfg, n_in, n_out)
        with self.lock:
            self.inflight -= worst
            self.spent += c
            self.errors = self.errors + 1 if err else 0
            self._write(pid, decoding, text, n_in, n_out, fin, usage, c, t0)
        if err and self.errors >= 3:
            raise SystemExit(f"3 consecutive API errors, last: {err}")

    def _write(self, pid, decoding, text, n_in, n_out, fin, usage, c, t0):
        a, cfg = self.a, self.cfg
        with ledger_lock(), open(LEDGER, "a") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": a.model,
                                 "api_model": cfg["model"], "tag": os.path.basename(self.dir), "pid": pid,
                                 "decoding": decoding, "in": n_in, "out": n_out, "cost": c}) + "\n")
        row = {"pid": pid, "decoding": decoding, "sample": 0, "text": text, "model": cfg["model"],
               "n_tokens": n_out, "in_tokens": n_in, "finish_reason": fin, "cost": c,
               "seconds": round(time.time() - t0, 2), "usage": usage}
        with open(self.gens, "a") as fh:
            fh.write(json.dumps(row) + "\n")


def first_turn(r, problem_text):
    return r.shots + [{"role": "user", "content": problem_text}]


def cmd_gen(a):
    r = Runner(a)
    done = {(g["pid"], g["decoding"]) for g in read_jsonl(r.gens) if not str(g.get("finish_reason", "")).startswith("error")}
    rows = load([SETS[s] for s in a.sets])
    if a.limit:  # pilot: first `limit` problems of every set
        rows = [x for s in a.sets for x in load([SETS[s]])[:a.limit]]
    todo = [x for x in rows if (x["pid"], "greedy") not in done]
    if a.dry_run:  # no API call, no ledger, no files: requests are built exactly as in a real run
        est_out = a.est_out or (1500 if r.task == "code" else 400)
        n_in = sum(sum(len(m["content"]) for m in first_turn(r, x["prompt"])) + len(r.system) for x in todo) // 3
        print(json.dumps({"model": a.model, "setting": a.setting, "sets": a.sets, "requests": len(todo),
                          "in_tokens_est": n_in, "out_tokens_est": est_out * len(todo),
                          "cost_est": round(cost(r.cfg, n_in, est_out * len(todo)), 2),
                          "cost_worst": round(cost(r.cfg, n_in, a.max_tokens * len(todo)), 2),
                          "spent": round(r.spent, 2), "cap": a.cap}))
        return
    print(f"{len(todo)}/{len(rows)} to generate; spent so far ${r.spent:.2f}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(r.ask, x["pid"], "greedy", first_turn(r, x["prompt"])) for x in todo]
        try:
            for i, fu in enumerate(as_completed(futs)):
                fu.result()
                if (i + 1) % 20 == 0:
                    print(f"  {i + 1}/{len(todo)} spent ${r.spent:.2f}", flush=True)
        except BaseException:
            for fu in futs:
                fu.cancel()
            raise
        finally:
            write_meta(r)


def history_content(text):
    from physllm.evaluation.extract import extract_code
    code = extract_code(text)
    if code is not None:
        return f"```python\n{code}```"
    return text if len(text) <= 4000 else text[:4000] + "\n[... truncated ...]"


def cmd_repair(a):
    """Round a: re-ask every problem whose round a-1 answer failed the truth-free self-check (feedback file
    written by scripts/self_check_feedback.py). Accepted answers are carried forward unchanged."""
    r = Runner(a)
    gens = read_jsonl(r.gens)
    by = {}
    for g in gens:
        by[(g["pid"], g["decoding"])] = g
    fbs = [{f["pid"]: f for f in read_jsonl(os.path.join(r.dir, f"feedback_round{k}.jsonl"))} for k in range(a.round)]
    fb = fbs[-1]
    if not fb:
        raise SystemExit(f"missing {r.dir}/feedback_round{a.round - 1}.jsonl")
    rows = load([SETS[s] for s in a.sets])
    if a.limit:
        rows = [x for s in a.sets for x in load([SETS[s]])[:a.limit]]
    dec = lambda k: "greedy" if k == 0 else f"round{k}"  # noqa: E731
    jobs = []
    for x in rows:
        pid = x["pid"]
        if (pid, dec(a.round)) in by and not str(by[(pid, dec(a.round))].get("finish_reason", "")).startswith("error"):
            continue
        prev = by.get((pid, dec(a.round - 1)))
        if prev is None:
            raise SystemExit(f"missing {dec(a.round - 1)} for {pid}")
        f = fb.get(pid)
        if f is None:
            raise SystemExit(f"no round-{a.round - 1} feedback for {pid}")
        if f["ok"]:
            row = dict(prev, decoding=dec(a.round), cost=0.0, carried=True)
            with open(r.gens, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            continue
        msgs = first_turn(r, x["prompt"])
        for k in range(a.round):
            msgs += [{"role": "assistant", "content": history_content(by[(pid, dec(k))]["text"])},
                     {"role": "user", "content": fbs[k][pid]["feedback"]}]
        jobs.append((pid, dec(a.round), msgs))
    n_new = len(jobs)
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for fut in [ex.submit(r.ask, *j) for j in jobs]:
                fut.result()
    finally:
        print(f"round {a.round}: {n_new} re-asked; spent ${r.spent:.2f}")
        write_meta(r)


def write_meta(r):
    gens = read_jsonl(r.gens)
    meta = {"model": r.a.model, "config": r.cfg, "setting": r.a.setting, "task": r.task,
            "max_tokens": r.a.max_tokens, "rows": len(gens),
            "cost": round(sum(g.get("cost", 0.0) for g in gens), 4),
            "in_tokens": sum(g.get("in_tokens", 0) for g in gens if not g.get("carried")),
            "out_tokens": sum(g.get("n_tokens", 0) for g in gens if not g.get("carried")),
            "errors": sum(str(g.get("finish_reason", "")).startswith("error") for g in gens)}
    with open(os.path.join(r.dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}))


def cmd_models(a):
    with open(CONFIG) as fh:
        cfg = json.load(fh)["models"]
    for prov in sorted({c["provider"] for c in cfg.values()}):
        try:
            if prov == "openai":
                ids = [m["id"] for m in get("https://api.openai.com/v1/models",
                                            {"authorization": f"Bearer {key(prov)}"})["data"]]
            elif prov == "anthropic":
                ids = [m["id"] for m in get("https://api.anthropic.com/v1/models?limit=100",
                                            {"x-api-key": key(prov), "anthropic-version": "2023-06-01"})["data"]]
            else:
                ids = [m["name"].split("/")[-1] for m in get(
                    "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                    {"x-goog-api-key": key(prov)})["models"]]
        except (SystemExit, Exception) as e:  # report every provider
            print(prov, "ERROR", e)
            continue
        for name, c in cfg.items():
            if c["provider"] == prov:
                print(f"{name:8s} {c['model']:28s} {'OK' if c['model'] in ids else 'NOT LISTED'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models")
    sub.add_parser("spent")
    for name in ("gen", "repair"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--setting", choices=SETTINGS, required=True)
        p.add_argument("--sets", nargs="+", choices=SETS, required=True)
        p.add_argument("--tag")
        p.add_argument("--limit", type=int)
        p.add_argument("--max-tokens", type=int, default=16384)
        p.add_argument("--cap", type=float, default=100.0)
        p.add_argument("--workers", type=int, default=1, help="concurrent requests")
        if name == "repair":
            p.add_argument("--round", type=int, required=True)
        else:
            p.add_argument("--dry-run", action="store_true", help="estimate tokens and cost; no API calls")
            p.add_argument("--est-out", type=int, help="expected output tokens per request for --dry-run")
    a = ap.parse_args()
    if a.cmd == "spent":
        print(f"${spent():.2f}")
    elif a.cmd == "models":
        cmd_models(a)
    elif a.cmd == "gen":
        cmd_gen(a)
    else:
        cmd_repair(a)


if __name__ == "__main__":
    main()
