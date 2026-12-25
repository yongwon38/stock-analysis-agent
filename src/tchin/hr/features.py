"""Point-in-time designs of the HR-CHIN stages. Row t uses days <= t; every scale is fitted on rows before ``v``.

The inputs are those of the saved R0 / R1-sparse runs (RA inputs, 22 groups, L = 120), so models differ in structure only.
"""
from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from src.tchin.ra.features import Inputs, standardize
from src.tchin.ra.features import stem

WINDOWS = (1, 5, 20, 120)                 # columns of the lag basis with R = 4
LAG_SETS = {2: (1, 2), 4: (0, 1, 2, 3)}   # R_q -> fixed lag windows (HR-SPEC §5.3: explicit dyads before learned ones)
LINEAR_ROLES = ("samsung", "sox", "kospi")
OWN = "samsung"


def shift_z(z: np.ndarray, names: list[str], group: str, v: int, by: float) -> np.ndarray:
    """The return columns of ``group`` in the linear shortcuts moved from day ``v`` on."""
    head = {OWN: "ret_", "sox": "sector_", "kospi": "market_"}.get(group)
    at = [i for i, c in enumerate(names) if head and c.startswith(head)]
    z = z.copy()
    if at:
        z[v:, at] += by
    return z


class Designs:
    """``get(name, v)`` -> (X [n, d], column names, group ids); X is not yet centered on the training rows."""

    def __init__(self, inp: Inputs, cfg: dict):
        self.inp, self.cfg = inp, cfg
        self.at = {g: i for i, g in enumerate(inp.layout.names)}
        self.rep = WINDOWS.index(cfg["representative_window"])
        self.pairs = [(self.at[a], self.at[b]) for a, b in cfg["pairs"]]
        miss = inp.missing[:, inp.rep_at].astype(float)
        self.miss5 = pd.DataFrame(miss).rolling(5, min_periods=1).mean().to_numpy()
        self.age = np.column_stack([
            inp.frame[f"{stem(c)}__age"].to_numpy(float) if f"{stem(c)}__age" in inp.frame else np.zeros(len(miss))
            for c in inp.rep])
        self.age = np.where(np.isfinite(self.age), self.age, inp.lookback)  # never observed: as old as the window
        vix = inp.frame["index_vix_close"].ffill(limit=5)  # REQ: SPEC-§1.2-05 (no unlimited fill)
        self.regime_raw = np.column_stack([
            np.log(vix / vix.rolling(250, min_periods=60).median()),
            np.log(inp.frame["kr_005930__rv20"].clip(lower=1e-6).ffill(limit=5))])
        self.regime_names = ("vix_vs_median", "own_vol20", "usd_krw_20d")
        self.stage = lru_cache(maxsize=64)(self._stage)
        self.get = lru_cache(maxsize=512)(self._get)

    def fit_rows(self, v: int) -> slice:
        return slice(self.inp.lookback - 1, v)

    def _stage(self, v: int):
        s = self.inp.stage(v, rs=(4,))
        return s.z.double().cpu().numpy(), s.u[4].double().cpu().numpy(), s.z_names

    def status(self, v: int, groups: list[int]) -> np.ndarray:
        """Missing share of the last five days and age of the listed inputs, standardized."""
        # REQ: HR-SPEC-§3 (mask and age; a missing return is never a zero return)
        return standardize(np.column_stack([self.miss5[:, groups], self.age[:, groups]]), self.fit_rows(v))

    def regime(self, v: int) -> np.ndarray:
        """Low-dimensional context known on day t."""
        return np.column_stack([standardize(self.regime_raw, self.fit_rows(v)), self.stage(v)[1][:, self.at["usd_krw"], 2]])

    def shifted(self, group: str, v: int, by: float) -> Designs:
        """The same designs with ``group`` moved by ``by`` standard deviations on the days from ``v`` on.

        Training rows are untouched, so scalers, knots and coefficients of block ``v`` stay those of the real fit.
        """
        # REQ: HR-SPEC-§5.4 (perturbation with the whole forward pass recomputed)
        out = copy.copy(self)

        def stage(q: int):
            z, u, zn = self.stage(q)
            u = u.copy()
            u[v:, self.at[group]] += by
            return shift_z(z, zn, group, v, by), u, zn

        out.stage = lru_cache(maxsize=2)(stage)
        out.get = lru_cache(maxsize=16)(out._get)
        return out

    def _get(self, name: str, v: int) -> tuple[np.ndarray, list[str], np.ndarray]:
        z, u, zn = self.stage(v)
        names = self.inp.layout.names
        kind, _, arg = name.partition(":")
        if kind == "linear":  # REQ: HR-SPEC-§4.1 — exact lags and statistics, mask and age
            g = [self.at[k] for k in LINEAR_ROLES]
            cols = [z, self.status(v, g)]
            return (np.column_stack(cols), [*zn, *(f"{k}_missing5" for k in LINEAR_ROLES), *(f"{k}_age" for k in LINEAR_ROLES)],
                    np.arange(z.shape[1] + 2 * len(g)))
        if kind == "main":  # inputs of the additive nonlinear stage: exact statistics and one scalar per group
            keep = [i for i, c in enumerate(zn) if not c.startswith("ret_lag") or c == "ret_lag0"]
            rest = [j for j, g in enumerate(names) if g != OWN]
            return (np.column_stack([z[:, keep], u[:, rest, self.rep]]), [*(zn[i] for i in keep), *(names[j] for j in rest)],
                    np.arange(len(keep) + len(rest)))
        if kind == "spline":  # REQ: HR-SPEC-§4.1 (sum_j a_j(u_j)), knots from the training rows
            x, cols, _ = self.get("main", v)
            width, fit = int(arg), x[self.fit_rows(v)]
            parts, labels, groups = [], [], []
            for j, c in enumerate(cols):
                st = SplineTransformer(n_knots=width - 2, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
                try:
                    st.fit(fit[:, [j]])
                    b = st.transform(x[:, [j]])
                except ValueError:  # an input that never varied yet has no quantile knots
                    b = np.zeros((len(x), width))
                parts.append(b)
                labels += [f"{c}#{k}" for k in range(b.shape[1])]
                groups += [j] * b.shape[1]
            return np.column_stack(parts), labels, np.array(groups)
        if kind == "pair":  # REQ: HR-SPEC-§5.2 — signed products of one scalar per group; mask and age as controls
            pairs = self.pairs[: int(arg)]
            used = sorted({j for p in pairs for j in p})
            st = self.status(v, used)
            half = st.shape[1] // 2
            x = np.column_stack([u[:, [a for a, _ in pairs], self.rep] * u[:, [b for _, b in pairs], self.rep],
                                 st[:, :half].mean(1), st[:, half:].mean(1)])
            # groups for the group lasso: pairs that share their first variable
            firsts = [a for a, _ in pairs]
            return x, [*(f"{names[a]}*{names[b]}" for a, b in pairs), "missing", "age"], np.array([*firsts, 900, 901])
        if kind == "lag":  # REQ: HR-SPEC-§5.3 — fixed lag dyads; the target's own dyads included
            ws = LAG_SETS[int(arg)]
            parts, labels, groups = [], [], []
            for k, (a, b) in enumerate([*self.pairs, (self.at[OWN], self.at[OWN])]):
                for i, r in enumerate(ws):
                    for s in ws[i + 1:] if a == b else ws:
                        parts.append(u[:, a, r] * u[:, b, s])
                        labels.append(f"{names[a]}[{WINDOWS[r]}]*{names[b]}[{WINDOWS[s]}]")
                        groups.append(k)
            return np.column_stack(parts), labels, np.array(groups)
        if kind == "diag":  # REQ: HR-SPEC-§5.1, §5.3 — sum_r w_r u_jr u_kr on the 4- and the 8-window basis
            r = int(arg)
            ur = u if r == 4 else self.inp.stage(v, rs=(4, r)).u[r].double().cpu().numpy()
            return (np.column_stack([ur[:, a] * ur[:, b] for a, b in self.pairs]),
                    [f"{names[a]}*{names[b]}#{k}" for a, b in self.pairs for k in range(r)], np.repeat(np.arange(len(self.pairs)), r))
        if kind == "regime":  # REQ: HR-SPEC-§5.3 — explicit regime x main product
            c = self.regime(v)
            own = [(self.at[OWN], r) for r in (0, 1, 2)]
            mains = own if arg == "target" else own + [(j, self.rep) for j, g in enumerate(names) if g != OWN]
            parts = [u[:, j, r] * c[:, k] for j, r in mains for k in range(c.shape[1])]
            labels = [f"{names[j]}[{WINDOWS[r]}]*{n}" for j, r in mains for n in self.regime_names]
            return np.column_stack(parts), labels, np.repeat(np.arange(len(mains)), c.shape[1])
        raise KeyError(name)


def purify(x: np.ndarray, u1: np.ndarray, u2: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """A product with its projection on the two mains (constant, linear, square) removed; the projection is fitted on
    training rows and only applied elsewhere, so the split depends on that reference sample."""
    # REQ: HR-SPEC-§5.4 (functional-ANOVA style removal, out-of-fold transform)
    b = np.column_stack([np.ones(len(x)), u1, u2, u1 ** 2, u2 ** 2])
    coef, *_ = np.linalg.lstsq(b[fit], x[fit], rcond=None)
    return x - b @ coef
