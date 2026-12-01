"""Isolated execution of untrusted model-generated solver code.

Layers of isolation (documented limits in README):
  1. Static AST policy: only numpy / scipy / math (+ a few pure stdlib modules) may be imported;
     file, process, reflection and dynamic-code builtins are rejected before execution.
  2. Separate `python -I` subprocess in a fresh temporary directory with a scrubbed environment
     (no HOME, tokens, proxy or scheduler variables), single-threaded BLAS.
  3. POSIX resource limits (address space, CPU time, file size, no core dumps) and a wall-clock
     timeout that kills the whole process group.
  4. Optional network namespace via `unshare -rn` when the kernel allows unprivileged user namespaces.
This is a best-effort sandbox, not a security boundary equivalent to a container/VM.
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np

ALLOWED_IMPORTS = {"numpy", "scipy", "math", "functools", "itertools", "typing", "collections",
                   "dataclasses", "__future__", "warnings", "cmath", "numbers", "operator"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals",
                "locals", "vars", "getattr", "setattr", "delattr", "memoryview", "exit", "quit", "help"}
BANNED_ATTRS = {"load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "fromfile", "tofile",
                "genfromtxt", "memmap", "ctypeslib", "ctypes", "system", "popen", "io", "DataSource"}

RUNNER = r'''
import json, sys, time, traceback
sys.path.insert(0, ".")
import numpy as np
GRIDS = json.loads(sys.argv[1])
res = {"status": "ok", "times": []}
try:
    import candidate
    fn = candidate.solve
except BaseException as e:
    res = {"status": "import_error", "error": (type(e).__name__ + ": " + str(e))[:400]}
else:
    arrays = {}
    for k, (nx, ny) in enumerate(GRIDS):
        t0 = time.time()
        try:
            h = np.asarray(fn(nx, ny), dtype=float)
        except BaseException as e:
            tb = traceback.format_exc().strip().splitlines()
            res = {"status": "runtime_error", "error": (type(e).__name__ + ": " + str(e))[:400],
                   "traceback_tail": tb[-3:]}
            break
        arrays["h%d" % k] = h
        res["times"].append(time.time() - t0)
    else:
        np.savez("out.npz", **arrays)
with open("result.json", "w") as fh:
    json.dump(res, fh)
'''


def strip_main_guard(code: str) -> str:
    """Drop top-level `if __name__ == "__main__":` blocks (never executed on import anyway)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    def is_guard(n):
        return (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__")

    if not any(is_guard(n) for n in tree.body):
        return code
    tree.body = [n for n in tree.body if not is_guard(n)]
    return ast.unparse(tree) + "\n"


def check_policy(code: str) -> str | None:
    """Return a violation message, or None when the code passes the static policy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax_error: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of '{a.name}' not allowed"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of '{node.id}' not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in BANNED_ATTRS:
                return f"attribute '{node.attr}' not allowed"
    return None


@lru_cache(maxsize=1)
def _netns_prefix() -> tuple:
    if sys.platform != "linux" or not shutil.which("unshare"):
        return ()
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
        return ("unshare", "-rn") if r.returncode == 0 else ()
    except Exception:
        return ()


def _clean_env(tmp: str) -> dict:
    env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    if sys.platform == "win32":  # local development only
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return env


def _limits(mem_bytes: int, cpu_s: int):
    def fn():
        import resource
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return fn


def run_solver(code: str, grids: list, timeout: float = 60.0, mem_mb: int = 4096,
               use_netns: bool = True) -> dict:
    """Execute `solve(nx, ny)` from `code` for each grid. Returns dict(status, arrays?, error?)."""
    code = strip_main_guard(code)
    violation = check_policy(code)
    if violation:
        return {"status": "syntax_error" if violation.startswith("syntax_error") else "policy",
                "error": violation}
    tmp = tempfile.mkdtemp(prefix="physllm_sbx_")
    try:
        with open(os.path.join(tmp, "candidate.py"), "w", encoding="utf-8") as fh:
            fh.write(code)
        with open(os.path.join(tmp, "runner.py"), "w", encoding="utf-8") as fh:
            fh.write(RUNNER)
        cmd = [sys.executable, "-I", "runner.py", json.dumps([list(g) for g in grids])]
        kw = {}
        if sys.platform != "win32":
            cmd = list(_netns_prefix() if use_netns else ()) + cmd
            kw["preexec_fn"] = _limits(mem_mb << 20, int(timeout) + 5)
        proc = subprocess.Popen(cmd, cwd=tmp, env=_clean_env(tmp), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, **kw)
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform != "win32":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            return {"status": "timeout", "error": f"exceeded {timeout:.0f}s"}
        rpath = os.path.join(tmp, "result.json")
        if not os.path.exists(rpath):
            tail = err.decode(errors="replace").strip().splitlines()[-3:]
            return {"status": "crash", "error": f"returncode {proc.returncode}: {' | '.join(tail)}"[:400]}
        with open(rpath) as fh:
            res = json.load(fh)
        if res["status"] == "ok":
            with np.load(os.path.join(tmp, "out.npz")) as z:
                res["arrays"] = [z[f"h{k}"] for k in range(len(grids))]
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
