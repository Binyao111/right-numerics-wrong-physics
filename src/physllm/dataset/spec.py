"""Structured problem specifications: the interface between language grounding and numerics.

A specification is the JSON form of a Problem's mathematical content:

    {"Lx": 2.0, "Ly": 1.0, "kx": "<expr>", "ky": "<expr>", "f": "<expr>",
     "bc": {"left":   {"type": "dirichlet" | "flux", "value": "<expr>"},
            "right":  {...}, "bottom": {...}, "top": {...}}}

with the same conventions as physllm.pde.problem (flux = outward normal Darcy flux). It is used for

  * the structured-parsing baseline: an LM emits a specification and the verified programmatic solver
    (reference_codes.render, style "vector") turns it into code;
  * grounding diagnostics: the specification implied by a generated solver is read back from its
    kxx / kyy / source / BOUNDARY header (header_spec) and compared with the gold problem component by
    component (component_accuracy).

Model-produced expressions are untrusted: they are parsed with `ast`, restricted to a small arithmetic
grammar (safe_expr) and re-emitted with ast.unparse before they are evaluated or rendered.
"""
from __future__ import annotations

import ast
import json
import re

import numpy as np

from ..pde.problem import BC, SIDES, Problem, eval_expr

FUNCS = {"sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "sinh", "cosh", "abs", "Abs", "where",
         "minimum", "maximum"}
NAMES = {"x", "y", "pi", "e"} | FUNCS
_ALIASES = {"arcsin": None, "absolute": "abs", "fabs": "abs", "power": None}
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.BitAnd, ast.BitOr, ast.Mod)
_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_MAX_LEN = 4000

SPEC_SYSTEM_PROMPT = """You are an expert in groundwater hydrology and numerical methods for partial differential equations.
Translate the steady-state Darcy flow problem described by the user into a structured JSON specification. A verified finite-volume solver will be run on your specification.

Governing equation: -div(K grad h) = f on the rectangle [0, Lx] x [0, Ly], where h is the hydraulic head, K the hydraulic conductivity (a scalar, or a diagonal tensor diag(K_xx, K_yy) if stated as anisotropic), and f the volumetric source term (positive = water added). The Darcy flux is q = -K grad h.

Specification format:
{"Lx": <number>, "Ly": <number>, "kx": "<expr>", "ky": "<expr>", "f": "<expr>",
 "bc": {"left": {"type": "dirichlet" or "flux", "value": "<expr>"}, "right": {...}, "bottom": {...}, "top": {...}}}
- left is the boundary x = 0, right is x = Lx, bottom is y = 0, top is y = Ly.
- kx and ky are the conductivities in the x and y directions (equal for an isotropic medium); f is the source term.
- "dirichlet": value is the prescribed head h on that side.
- "flux": value is the outward normal Darcy flux (-K grad h) . n, where n is the outward unit normal: 0 means no flow, a negative value means water flows into the domain.
- Every <expr> is a Python/NumPy expression in x and y using numbers, + - * / **, parentheses, comparisons, & and |, pi, e and the functions sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh, abs, where, minimum, maximum. Use where(condition, a, b) for piecewise-defined values.

Answer with a single ```json code block containing only the specification."""


# ----------------------------------------------------------------------------- safe expressions
class _Normalise(ast.NodeTransformer):
    """np.sin -> sin, numpy.where -> where, logical_and(a, b) -> a & b; reject anything else."""

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy", "math"):
            name = _ALIASES.get(node.attr, node.attr)
            if name is None:
                raise ValueError(f"function {node.attr} not allowed")
            return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
        raise ValueError("attribute access not allowed")

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("logical_and", "logical_or") and len(node.args) == 2:
            op = ast.BitAnd() if node.func.id == "logical_and" else ast.BitOr()
            return ast.copy_location(ast.BinOp(left=node.args[0], op=op, right=node.args[1]), node)
        return node


def _check(node) -> None:
    if isinstance(node, ast.Expression):
        return _check(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric constants allowed")
        return
    if isinstance(node, ast.Name):
        if node.id not in NAMES:
            raise ValueError(f"unknown name {node.id}")
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BINOPS):
            raise ValueError("operator not allowed")
        _check(node.left), _check(node.right)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ValueError("operator not allowed")
        return _check(node.operand)
    if isinstance(node, ast.Compare):
        if not all(isinstance(o, _CMPOPS) for o in node.ops):
            raise ValueError("comparison not allowed")
        _check(node.left)
        for c in node.comparators:
            _check(c)
        return
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in FUNCS) or node.keywords:
            raise ValueError("call not allowed")
        for a in node.args:
            _check(a)
        return
    raise ValueError(f"syntax {type(node).__name__} not allowed")


def safe_expr(expr) -> str:
    """Validated, canonical single-line form of an expression (numbers are accepted as-is)."""
    if isinstance(expr, bool):
        raise ValueError("boolean is not an expression")
    if isinstance(expr, (int, float)):
        if not np.isfinite(expr):
            raise ValueError("non-finite number")
        return repr(float(expr))
    if not isinstance(expr, str) or not expr.strip() or len(expr) > _MAX_LEN:
        raise ValueError("expression must be a non-empty string")
    tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")
    tree = ast.fix_missing_locations(_Normalise().visit(tree))
    _check(tree)
    return ast.unparse(tree.body)


# ----------------------------------------------------------------------------- spec <-> problem
def problem_to_spec(p: Problem) -> dict:
    return {"Lx": float(p.Lx), "Ly": float(p.Ly), "kx": p.kx, "ky": p.ky, "f": p.f,
            "bc": {s: {"type": p.bcs[s].kind, "value": p.bcs[s].value} for s in SIDES}}


def spec_json(p: Problem) -> str:
    s = problem_to_spec(p)
    lines = [f' "Lx": {json.dumps(s["Lx"])}, "Ly": {json.dumps(s["Ly"])},',
             f' "kx": {json.dumps(s["kx"])},', f' "ky": {json.dumps(s["ky"])},', f' "f": {json.dumps(s["f"])},',
             ' "bc": {']
    for i, side in enumerate(SIDES):
        sep = "," if i < len(SIDES) - 1 else ""
        lines.append(f'  "{side}": {json.dumps(s["bc"][side])}{sep}')
    return "{\n" + "\n".join(lines) + "\n }\n}"


_KIND = {"dirichlet": "dirichlet", "head": "dirichlet", "fixed_head": "dirichlet", "flux": "flux",
         "neumann": "flux", "noflow": "noflow", "no-flow": "noflow", "no_flow": "noflow"}


def normalise_spec(d: dict) -> dict:
    """Validate a parsed specification and return it in canonical form (raises ValueError)."""
    if not isinstance(d, dict):
        raise ValueError("specification is not an object")
    out = {}
    for k in ("Lx", "Ly"):
        v = d.get(k, d.get(k.lower()))
        if isinstance(v, str):
            v = float(eval_expr(safe_expr(v), np.zeros(1), np.zeros(1))[0])
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"bad {k}")
        out[k] = float(v)
    kx, ky = d.get("kx", d.get("K")), d.get("ky", d.get("K"))
    if kx is None or ky is None:
        raise ValueError("missing conductivity")
    out["kx"], out["ky"] = safe_expr(kx), safe_expr(ky)
    if "f" not in d:
        raise ValueError("missing f")
    out["f"] = safe_expr(d["f"])
    bcs = d.get("bc", d.get("bcs"))
    if not isinstance(bcs, dict) or set(bcs) != set(SIDES):
        raise ValueError("bc must define exactly left, right, bottom, top")
    out["bc"] = {}
    for s in SIDES:
        b = bcs[s]
        if not isinstance(b, dict):
            raise ValueError(f"bad bc {s}")
        kind = _KIND.get(str(b.get("type", b.get("kind", ""))).strip().lower())
        if kind is None:
            raise ValueError(f"bad bc type on {s}")
        if kind == "noflow":
            kind, val = "flux", "0"
        else:
            if "value" not in b:
                raise ValueError(f"missing bc value on {s}")
            val = safe_expr(b["value"])
        out["bc"][s] = {"type": kind, "value": val}
    if not any(b["type"] == "dirichlet" for b in out["bc"].values()):
        raise ValueError("no dirichlet side")
    return out


_JSON_FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n(.*?)```", re.S)


def _balanced_objects(text: str):
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            elif ch != "\\":
                esc = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start:i + 1]


def parse_spec(text: str) -> tuple[dict | None, str | None]:
    """(canonical spec, None) or (None, error kind) for a model answer."""
    from ..evaluation.extract import strip_thinking
    body = strip_thinking(text or "")
    cands = _JSON_FENCE.findall(body)[::-1] + list(_balanced_objects(body))[::-1]
    if not cands:
        return None, "no_spec"
    err = "invalid_json"
    for c in cands:
        try:
            d = json.loads(c)
        except json.JSONDecodeError:
            continue
        try:
            return normalise_spec(d), None
        except (ValueError, SyntaxError, TypeError, ArithmeticError):
            err = "invalid_spec"
    return None, err


def spec_to_problem(spec: dict, like: Problem, pid: str | None = None) -> Problem:
    """Problem with the specification's mathematics and the evaluation grid of `like` (the gold problem)."""
    return Problem(pid=pid or like.pid, Lx=spec["Lx"], Ly=spec["Ly"], kx=spec["kx"], ky=spec["ky"], f=spec["f"],
                   bcs={s: BC(spec["bc"][s]["type"], spec["bc"][s]["value"]) for s in SIDES},
                   family=dict(like.family), exact=None, base_grid=like.base_grid, desc={}, seed=like.seed)


def spec_to_code(spec: dict, like: Problem) -> str:
    from .reference_codes import render
    return render(spec_to_problem(spec, like), "vector")


# ----------------------------------------------------------------------------- spec implied by solver code
class _Subst(ast.NodeTransformer):
    """Rename the function arguments to x, y and inline known constants / straight-line assignments."""

    def __init__(self, env: dict, args: list):
        self.env, self.args = env, args

    def visit_Name(self, node):
        if node.id in self.args:
            return ast.copy_location(ast.Name(id="xy"[self.args.index(node.id)], ctx=ast.Load()), node)
        if node.id in self.env:
            v = self.env[node.id]
            return ast.copy_location(ast.Constant(v) if isinstance(v, float) else _clone(v), node)
        return node


def _clone(node):
    return ast.parse(ast.unparse(node), mode="eval").body


def _bind(env: dict, target, value) -> bool:
    if isinstance(target, ast.Name):
        env[target.id] = value
        return True
    if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
        return all(_bind(env, t, v) for t, v in zip(target.elts, value.elts))
    return False


def _is_zero_term(n) -> bool:
    """0 * x, 0 * y, x * 0, 0.0 * X ... (broadcasting idiom)."""
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
        for a in (n.left, n.right):
            if isinstance(a, ast.Constant) and a.value == 0:
                return True
    return False


class _DropZero(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Add):
            if _is_zero_term(node.left) or (isinstance(node.left, ast.Constant) and node.left.value == 0):
                return node.right
            if _is_zero_term(node.right):
                return node.left
        return node


def _ret_expr(fn, env) -> str:
    args = [a.arg for a in fn.args.args[:2]]
    local = dict(env)
    for st in fn.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            val = _Subst(local, args).visit(_clone(st.value))
            if not _bind(local, st.targets[0], val):
                raise ValueError(f"{fn.name}: unsupported assignment")
            for a in args:  # an assignment to the coordinates themselves cannot be inlined
                local.pop(a, None)
            continue
        if isinstance(st, ast.Return) and st.value is not None:
            return _expr_from(st.value, local, args)
        raise ValueError(f"{fn.name} is not straight-line code")
    raise ValueError(f"{fn.name} has no return")


def _expr_from(node, env, args) -> str:
    node = _Subst(env, args).visit(ast.Expression(body=_clone(node)))
    node = ast.fix_missing_locations(_DropZero().visit(node))
    return safe_expr(ast.unparse(node.body))


def header_spec(code: str) -> dict:
    """Specification implied by a solver written with the kxx/kyy/source/BOUNDARY header (raises ValueError)."""
    tree = ast.parse(code)
    env, fns, bnd = {}, {}, None
    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            tgt = st.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "BOUNDARY" and isinstance(st.value, ast.Dict):
                bnd = st.value
                continue
            try:
                val = ast.literal_eval(st.value)
            except (ValueError, SyntaxError, TypeError):
                val = None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                _bind(env, tgt, ast.Constant(float(val)))
            elif isinstance(val, tuple) and all(isinstance(v, (int, float)) for v in val):
                _bind(env, tgt, ast.Tuple(elts=[ast.Constant(float(v)) for v in val], ctx=ast.Load()))
            elif isinstance(tgt, (ast.Name, ast.Tuple)):
                try:  # module-level arithmetic constants such as S2 = 2 * S ** 2
                    _bind(env, tgt, _Subst(env, []).visit(_clone(st.value)))
                except (ValueError, SyntaxError, TypeError):
                    pass
        elif isinstance(st, ast.FunctionDef):
            fns[st.name] = st

    def num(*names):
        for k in names:
            if k in env:
                return float(eval_expr(safe_expr(ast.unparse(env[k])), np.zeros(1), np.zeros(1))[0])
        return None

    lx, ly = num("LX", "Lx", "LENGTH_X"), num("LY", "Ly", "LENGTH_Y")
    if lx is None or ly is None or not {"kxx", "kyy", "source"} <= set(fns) or bnd is None:
        raise ValueError("no kxx/kyy/source/BOUNDARY header")
    spec = {"Lx": lx, "Ly": ly, "kx": _ret_expr(fns["kxx"], env), "ky": _ret_expr(fns["kyy"], env),
            "f": _ret_expr(fns["source"], env), "bc": {}}
    for k, v in zip(bnd.keys, bnd.values):
        side = ast.literal_eval(k)
        if not (isinstance(v, ast.Tuple) and len(v.elts) == 2 and isinstance(v.elts[1], ast.Lambda)):
            raise ValueError("BOUNDARY entries must be (kind, lambda x, y: ...)")
        lam = v.elts[1]
        spec["bc"][side] = {"type": ast.literal_eval(v.elts[0]),
                            "value": _expr_from(lam.body, env, [a.arg for a in lam.args.args[:2]])}
    return normalise_spec(spec)


# ----------------------------------------------------------------------------- component accuracy
COMPONENTS = ("domain", "K", "f") + tuple(f"bc_{s}" for s in SIDES)
RTOL = 1e-3


def _close(a, g) -> bool:
    a, g = np.asarray(a, float), np.asarray(g, float)
    if not np.all(np.isfinite(a)):
        return False
    return bool(np.max(np.abs(a - g)) <= RTOL * max(float(np.max(np.abs(g))), 1e-12) + 1e-12)


def _ev(expr, X, Y):
    with np.errstate(all="ignore"):
        return eval_expr(expr, X, Y)


def component_accuracy(spec: dict, gold: Problem) -> dict:
    """Per-component agreement of a canonical spec with the gold problem, evaluated numerically on the
    fine verification grid (cell centres for K and f, face midpoints for boundary data)."""
    nx, ny = gold.grids[-1]
    X, Y = gold.cell_centers(nx, ny)
    out = {"domain": abs(spec["Lx"] - gold.Lx) <= 1e-9 * gold.Lx and abs(spec["Ly"] - gold.Ly) <= 1e-9 * gold.Ly}
    try:
        out["K"] = _close(_ev(spec["kx"], X, Y), _ev(gold.kx, X, Y)) and _close(_ev(spec["ky"], X, Y),
                                                                               _ev(gold.ky, X, Y))
    except Exception:
        out["K"] = False
    try:
        out["f"] = _close(_ev(spec["f"], X, Y), _ev(gold.f, X, Y))
    except Exception:
        out["f"] = False
    xc, yc = X[:, 0], Y[0, :]
    face = {"left": (np.zeros(ny), yc), "right": (np.full(ny, gold.Lx), yc),
            "bottom": (xc, np.zeros(nx)), "top": (xc, np.full(nx, gold.Ly))}
    for s in SIDES:
        b, g = spec["bc"][s], gold.bcs[s]
        try:
            ok = b["type"] == g.kind and _close(_ev(b["value"], *face[s]), _ev(g.value, *face[s]))
        except Exception:
            ok = False
        out[f"bc_{s}"] = ok
    out["all"] = all(out[c] for c in COMPONENTS)
    return out
