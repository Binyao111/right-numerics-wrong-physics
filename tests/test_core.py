"""Core correctness tests: reference solver, verifier calibration, sandbox, extraction, data splits."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from physllm.dataset.families import is_ood, sample_problem
from physllm.dataset.reference_codes import CORRECT_STYLES, render
from physllm.evaluation.extract import extract_code
from physllm.evaluation.metrics import pass_at_k
from physllm.evaluation.sandbox import run_solver
from physllm.evaluation.verify import verify
from physllm.pde.problem import eval_expr
from physllm.pde.reference_solver import solve_reference
from physllm.pde.validation import compute_truth

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "problems")


def _problem(fam, seed=3):
    return sample_problem(np.random.default_rng(seed), "t", seed, fam)


MMS = {"k": "smooth", "src": "mms", "bc": "mixed_flux", "dom": "rect", "mode": "mms"}
LAYERED = {"k": "layered", "src": "wells", "bc": "mixed_flux", "dom": "unit", "mode": "reference"}


def test_reference_solver_second_order_on_mms():
    p = _problem(MMS)
    errs = []
    for m in (1, 2, 4):
        nx, ny = m * p.base_grid[0], m * p.base_grid[1]
        X, Y = p.cell_centers(nx, ny)
        errs.append(np.sqrt(np.mean((solve_reference(p, nx, ny) - eval_expr(p.exact, X, Y)) ** 2)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.8), orders


@pytest.mark.parametrize("fam", [MMS, LAYERED])
def test_correct_styles_pass_and_mutants_fail(fam):
    p = _problem(fam)
    tr = compute_truth(p)
    for style in CORRECT_STYLES:
        r = verify(p, tr, code=render(p, style))
        assert r["numerical_pass"], (style, r)
    for style in ("dir_full", "flux_sign", "src_sign"):
        r = verify(p, tr, code=render(p, style))
        assert r["exec_ok"] and not r["numerical_pass"], (style, r)
    if fam["k"] == "layered":
        assert not verify(p, tr, code=render(p, "arith"))["numerical_pass"]


def test_overflowing_output_fails_cleanly():
    p = _problem(MMS)
    tr = compute_truth(p)
    code = ("import numpy as np\ndef solve(nx, ny):\n"
            "    return np.full((nx, ny), 1.0 if nx == %d else 1e300)" % p.grids[0][0])
    r = verify(p, tr, code=code)
    assert r["exec_ok"] and not r["numerical_pass"], r


def test_sandbox_policy_and_timeout():
    assert run_solver("import os\ndef solve(nx, ny):\n    return 0", [(4, 4)])["status"] == "policy"
    assert run_solver("def solve(nx, ny):\n    return open('x')", [(4, 4)])["status"] == "policy"
    r = run_solver("def solve(nx, ny):\n    while True:\n        pass", [(4, 4)], timeout=2)
    assert r["status"] == "timeout"
    r = run_solver("import numpy as np\ndef solve(nx, ny):\n    return np.ones((nx, ny))", [(4, 3), (8, 6)])
    assert r["status"] == "ok" and r["arrays"][1].shape == (8, 6)


def test_extract_code():
    code = "def solve(nx, ny):\n    return 1\n"
    assert extract_code(f"<think>```python\nx=1\n```</think>\nAnswer:\n```python\n{code}```") == code
    assert extract_code(f"<think>still thinking ```python\n{code}```") is None
    assert extract_code(f"```python\n{code}") == code  # truncated closing fence
    assert extract_code("no code here") is None


def test_pass_at_k():
    assert pass_at_k(5, 0, 1) == 0.0 and pass_at_k(5, 5, 5) == 1.0
    assert pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert pass_at_k(5, 1, 5) == 1.0


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "train.jsonl")), reason="dataset not generated")
def test_splits_disjoint_and_ood_exclusive():
    from physllm.evaluation.evaluate import load_problems
    phys, prompts = {}, {}
    for split in ("train", "val", "test_id", "test_ood"):
        path = os.path.join(DATA, f"{split}.jsonl")
        with open(path) as fh:
            rows = [json.loads(l) for l in fh]
        for r in rows:
            assert is_ood(r["family"]) == (split == "test_ood"), (split, r["family"])
        probs = load_problems([path])
        phys[split] = {p.physics_key() for p in probs.values()}
        assert len(phys[split]) == len(rows), f"duplicate problems within {split}"
        prompts[split] = {r["prompt"] for r in rows}
    for a in phys:
        for b in phys:
            if a < b:
                assert not phys[a] & phys[b], (a, b)
                assert not prompts[a] & prompts[b], (a, b)
