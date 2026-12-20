"""Predictive-distribution metrics: NLL, CRPS, central-interval coverage, PIT.

# REQ: SPEC-§8.1-09, PAPER-§7.2-05, SPEC-§8.1-10 (per-horizon only)

Distributions are normal or location-scale Student-t. loc/scale/df broadcast against y.
Pairs with any NaN are dropped (consistently for y and the distribution parameters).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special, stats


@dataclass(frozen=True)
class Dist:
    family: Literal["t", "normal"]
    loc: np.ndarray
    scale: np.ndarray
    df: np.ndarray | None = None

    def __post_init__(self):
        if self.family not in ("t", "normal"):
            raise ValueError(f"unknown family {self.family!r}")
        loc = np.asarray(self.loc, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        if np.any(scale <= 0):  # NaN passes through (dropped later)
            raise ValueError("scale must be > 0")
        object.__setattr__(self, "loc", loc)
        object.__setattr__(self, "scale", scale)
        if self.family == "t":
            if self.df is None:
                raise ValueError("t family requires df")
            df = np.asarray(self.df, dtype=float)
            if np.any(df <= 0):
                raise ValueError("df must be > 0")  # df <= 2 (infinite variance) is allowed
            object.__setattr__(self, "df", df)
        else:
            object.__setattr__(self, "df", None)


def _prep(y, dist: Dist):
    y = np.atleast_1d(np.asarray(y, dtype=float))
    loc, sc = np.atleast_1d(dist.loc), np.atleast_1d(dist.scale)
    if any(p.shape[0] not in (1, y.shape[0]) for p in (loc, sc)):
        raise ValueError("length mismatch between y and distribution parameters")
    parts = [y, loc, sc] + ([np.atleast_1d(dist.df)] if dist.df is not None else [])
    b = [a.ravel() for a in np.broadcast_arrays(*parts)]
    ok = np.ones(b[0].shape, dtype=bool)
    for a in b:
        ok &= ~np.isnan(a)
    b = [a[ok] for a in b]
    return b[0], b[1], b[2], (b[3] if dist.df is not None else None), ok


def _logpdf(y, loc, scale, df):
    z = (y - loc) / scale
    if df is None:
        return stats.norm.logpdf(z) - np.log(scale)
    return stats.t.logpdf(z, df) - np.log(scale)


def nll(y, dist: Dist) -> float:
    """Mean negative log-likelihood of y under dist."""
    y, loc, sc, df, _ = _prep(y, dist)
    return float(-np.mean(_logpdf(y, loc, sc, df)))


def crps(y, dist: Dist) -> float:
    """Mean closed-form CRPS.

    Normal: Gneiting & Raftery (2007), JASA 102(477), eq. (21):
        CRPS = sigma * [ z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ].
    Student-t: Jordan, Kruger & Lerch (2019), J. Stat. Software 90(12) (scoringRules),
    for standardized z and df nu > 1:
        CRPS = sigma * { z(2F_nu(z) - 1) + 2 f_nu(z) (nu + z^2)/(nu - 1)
                         - 2 sqrt(nu) B(1/2, nu - 1/2) / ((nu - 1) B(1/2, nu/2)^2) }.
    CRPS is infinite for nu <= 1 (undefined mean), so that raises ValueError.
    """
    y, loc, sc, df, _ = _prep(y, dist)
    z = (y - loc) / sc
    if df is None:
        out = z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)
    else:
        if np.any(df <= 1):
            raise ValueError("CRPS of Student-t requires df > 1")
        # log-form of the Beta ratio for stability at large df
        log_const = (np.log(2) + 0.5 * np.log(df) + special.betaln(0.5, df - 0.5)
                     - np.log(df - 1) - 2 * special.betaln(0.5, df / 2))
        out = (z * (2 * stats.t.cdf(z, df) - 1)
               + 2 * stats.t.pdf(z, df) * (df + z**2) / (df - 1)
               - np.exp(log_const))
    return float(np.mean(sc * out))


def _ppf_std(p, df):
    return stats.norm.ppf(p) if df is None else stats.t.ppf(p, df)


def coverage(y, dist: Dist, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    """Empirical share of y inside the central interval at each nominal level."""
    y, loc, sc, df, _ = _prep(y, dist)
    res = {}
    for lv in levels:
        q = _ppf_std(0.5 + lv / 2, df)
        res[lv] = float(np.mean(np.abs(y - loc) <= q * sc))
    return res


def pit(y, dist: Dist) -> np.ndarray:
    """Probability integral transform F(y) (NaN pairs dropped)."""
    y, loc, sc, df, _ = _prep(y, dist)
    z = (y - loc) / sc
    return stats.norm.cdf(z) if df is None else stats.t.cdf(z, df)
