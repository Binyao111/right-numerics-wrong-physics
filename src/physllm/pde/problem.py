"""Structured description of a 2-D steady Darcy problem.

    -div(K grad h) = f   on  [0, Lx] x [0, Ly],   K = diag(kx, ky)

Boundary conditions per side ("left": x=0, "right": x=Lx, "bottom": y=0, "top": y=Ly):
  * dirichlet: h = g(x, y)
  * flux:      outward normal Darcy flux  q_out = (-K grad h) . n = value(x, y)
               (q_out = 0 is a no-flow boundary, q_out < 0 is inflow)

All coefficient fields are stored as NumPy-evaluable expression strings in x, y.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

SIDES = ("left", "right", "bottom", "top")

_EXPR_ENV = {
    "pi": np.pi, "e": np.e,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log,
    "sqrt": np.sqrt, "tanh": np.tanh, "sinh": np.sinh, "cosh": np.cosh,
    "abs": np.abs, "Abs": np.abs, "where": np.where,
    "minimum": np.minimum, "maximum": np.maximum,
}


def eval_expr(expr: str, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Evaluate a trusted, generator-produced expression on arrays X, Y."""
    env = dict(_EXPR_ENV)
    env["x"], env["y"] = X, Y
    val = eval(expr, {"__builtins__": {}}, env)  # noqa: S307 - expressions are produced by our generator
    return np.broadcast_to(np.asarray(val, dtype=float), np.broadcast(X, Y).shape).copy()


@dataclass
class BC:
    kind: str   # "dirichlet" | "flux"
    value: str  # expression in x, y

    def __post_init__(self):
        assert self.kind in ("dirichlet", "flux"), self.kind


@dataclass
class Problem:
    pid: str
    Lx: float
    Ly: float
    kx: str
    ky: str
    f: str
    bcs: dict  # side -> BC
    family: dict = field(default_factory=dict)   # axis labels: k, src, bc, dom, mode
    exact: Optional[str] = None                  # manufactured solution (mode == "mms")
    base_grid: tuple = (32, 32)                  # coarse evaluation grid (nx, ny); fine = 2x
    desc: dict = field(default_factory=dict)     # structured info for natural-language rendering
    seed: int = 0

    def __post_init__(self):
        self.bcs = {s: (b if isinstance(b, BC) else BC(**b)) for s, b in self.bcs.items()}
        assert set(self.bcs) == set(SIDES), self.bcs.keys()
        assert any(b.kind == "dirichlet" for b in self.bcs.values()), "need >= 1 Dirichlet side"
        self.base_grid = tuple(int(v) for v in self.base_grid)

    @property
    def grids(self):
        nx, ny = self.base_grid
        return [(nx, ny), (2 * nx, 2 * ny)]

    def cell_centers(self, nx: int, ny: int):
        xc = (np.arange(nx) + 0.5) * self.Lx / nx
        yc = (np.arange(ny) + 0.5) * self.Ly / ny
        return np.meshgrid(xc, yc, indexing="ij")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bcs"] = {s: asdict(b) for s, b in self.bcs.items()}
        d["base_grid"] = list(self.base_grid)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(**d)

    def physics_key(self) -> str:
        """Hash of the mathematical content (used for de-duplication / leakage checks)."""
        payload = json.dumps(
            {"Lx": self.Lx, "Ly": self.Ly, "kx": self.kx, "ky": self.ky, "f": self.f,
             "bcs": {s: [b.kind, b.value] for s, b in sorted(self.bcs.items())}},
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:16]
