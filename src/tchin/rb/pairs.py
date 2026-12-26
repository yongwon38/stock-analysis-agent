"""Typed product dictionary: which past value of one series times which past value of another (RB-SPEC §3.2, §10.1)."""
from __future__ import annotations

import re

import numpy as np

from src.tchin.ra.shortcuts import fit_scaler
from src.tchin.rb.bank import cum
from src.tchin.stdf.data import lag_inputs

NN_TOKENS = ("l0", "l1", "l5", "w5", "w20")


def lag_dyads(x: np.ndarray, spec: np.ndarray) -> np.ndarray:
    """O(n*q). spec=[q,4]: j, k, lag_a, lag_b. NaN remains missing."""
    # REQ: RB-SPEC-§10.1 (the example of the spec, unchanged)
    if x.ndim != 2 or spec.ndim != 2 or spec.shape[1] != 4:
        raise ValueError("Invalid history or lag dictionary")
    j, k, a, b = spec.T
    n, p = x.shape
    if np.any((j < 0) | (j >= p) | (k < 0) | (k >= p)
              | (a < 0) | (b < 0)):
        raise ValueError("Invalid column or future lag")
    if n == 0:
        return np.empty((0, spec.shape[0]), dtype=np.float64)
    t = np.arange(n)[:, None]
    ia, ib = t - a[None, :], t - b[None, :]
    valid = (ia >= 0) & (ib >= 0)
    xa = x[np.maximum(ia, 0), j[None, :]]
    xb = x[np.maximum(ib, 0), k[None, :]]
    return np.where(valid & np.isfinite(xa) & np.isfinite(xb),
                    xa * xb, np.nan)


def token(x: np.ndarray, kind: str) -> np.ndarray:
    """x: today's value; lK: K rows ago; wK: sum of the last K rows; bP_Q: mean of the rows P..Q ago."""
    if kind in ("x", "l0"):
        return x
    if kind[0] == "l":
        k = int(kind[1:])
        return np.concatenate([np.full(k, np.nan), x[:-k]])
    if kind[0] == "w":
        return cum(x, int(kind[1:]))
    p, q = map(int, re.fullmatch(r"b(\d+)_(\d+)", kind).groups())
    w = np.zeros((1, q + 1))
    w[0, p:] = 1
    return lag_inputs(x[:, None], w)[:, 0, 0]


class Dictionary:
    """Columns ``a[token] * b[token]``. ``rows``: (a, token, b, token); ``group``: pair of each column; ``diff``: smoothness rows."""

    def __init__(self, prim: dict[str, np.ndarray], c: dict, kind: str = "lag", rename: dict | None = None, drop: tuple = ()):
        self.rows, self.group, self.pairs, diff = [], [], [], []
        pairs = [(a, b) for a, b in c["lag"] if a not in drop and b not in drop]
        la, lb = {"lag": (c["lag_a"], c["lag_b"]), "static": ([0], [0]), "window": (c["bins_a"], c["bins_b"])}[kind]
        name = lambda q: f"b{q[0]}_{q[1]}" if isinstance(q, list) else f"l{q}"  # noqa: E731
        at = lambda q: (q[0] + q[1]) / 2 if isinstance(q, list) else q  # noqa: E731
        for a, b in pairs:
            first = len(self.rows)
            for i, p in enumerate(la):
                for j, q in enumerate(lb):
                    self._add(a, name(p), b, name(q), len(self.pairs))
                    # REQ: RB-SPEC-§5.2 (differences along one lag with the other fixed, scaled by the spacing)
                    if i:
                        diff.append((first + (i - 1) * len(lb) + j, first + i * len(lb) + j, at(p) - at(la[i - 1])))
                    if j:
                        diff.append((first + i * len(lb) + j - 1, first + i * len(lb) + j, at(q) - at(lb[j - 1])))
            self.pairs.append(f"{a}*{b}")
        for a, ta, b, tbs in c["window"]:
            if a in drop or b in drop:
                continue
            for tb in tbs[1:2] if kind == "static" and len(tbs) > 1 else tbs:
                self._add(a, ta, b, tb, len(self.pairs))
            self.pairs.append(f"{a}*{b}" if a != b else f"{a} own lags")
        if len(set(self.rows)) != len(self.rows):
            raise ValueError("duplicate product")
        rename = rename or {}
        self.tokens = list(dict.fromkeys([(rename.get(r[0], r[0]), r[1]) for r in self.rows] + [(rename.get(r[2], r[2]), r[3]) for r in self.rows]))
        at_ = {k: i for i, k in enumerate(self.tokens)}
        self.spec = np.array([[at_[rename.get(a, a), ta], at_[rename.get(b, b), tb], 0, 0] for a, ta, b, tb in self.rows])
        self.raw = np.column_stack([token(prim[k], t) for k, t in self.tokens])
        self.group = np.array([*self.group, len(self.pairs)])  # the last column is the share of missing products
        self.names = [*(f"{a}[{ta}]*{b}[{tb}]" for a, ta, b, tb in self.rows), "missing"]
        q = len(self.names)
        self.diff = np.zeros((len(diff), q))
        for r, (i, j, gap) in enumerate(diff):
            self.diff[r, [i, j]] = -1 / gap ** 0.5, 1 / gap ** 0.5

    def _add(self, a: str, ta: str, b: str, tb: str, g: int) -> None:
        self.rows.append((a, ta, b, tb))
        self.group.append(g)

    def design(self, v: int, first: int = 119) -> np.ndarray:
        """Products of inputs that were winsorized and scaled on the rows before v; a missing input leaves a missing product."""
        # REQ: RB-SPEC-§3.2 (marginal standardization first; the product is centered and scaled by the stage)
        s = fit_scaler(self.raw, slice(first, v))
        z = (np.clip(self.raw, s["lo"], s["hi"]) - s["mean"]) / s["sd"]
        x = lag_dyads(z, self.spec)
        return np.column_stack([x, np.isnan(x).mean(1)])


def nn_inputs(prim: dict[str, np.ndarray], c: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The same series, lags and pairs for the learned products: raw tokens [n, p, R] and pair indices."""
    # REQ: RB-SPEC-§4.2 (E6 shares the primitives, lags and pairs of E5-P)
    pairs = [*c["lag"], *([a, b] for a, _, b, _ in c["window"])]
    names = list(dict.fromkeys(k for q in pairs for k in q))
    u = np.stack([np.column_stack([token(prim[k], t) for t in NN_TOKENS]) for k in names], 1)
    return u, np.array([[names.index(a), names.index(b)] for a, b in pairs]), names
