"""Variable-wise multi-scale temporal basis: fixed value basis b~_jb, fixed lag basis psi_a, path-centered z.

# REQ: SPEC-§2.1-01~04, SPEC-§2.1-07, SPEC-§2.1-08, PAPER-§3.1-01, PAPER-§3.1-02
# REQ: SPEC-§1.2-06, PAPER-§2.2-04 (knots, centering, scales from the fitting rows only)
# REQ: SPEC-§5-01, SPEC-§5-02, PAPER-§5.2-08 (day x variable x basis cache; windows are never materialized)

    z[t, j, a, b] = sum_{l=0}^{L-1} psi_a(l) * b~_jb(x[t-l, j])

z has no trainable parameter, so it is computed once per fold as a causal convolution of the day cache.
z is centered on the fitting rows' windows (the path distribution Q_j), which centers u = Wz for every W.

Choices the source leaves open:
- values: cubic B-splines, d_b = 8 (the SPEC-§5 example), interior knots at fitting-row quantiles;
- masks and ages enter as one linear centered column each (a mask is binary);
- a missing value contributes 0 after centering (the reference); its mask column carries the missingness;
- a path outside the range seen on the fitting rows is held at that range (``z_lo``, ``z_hi``): the splines already
  clamp x, but mask and age columns are linear, and one that is constant for years and then changes (a series that
  starts late) would reach many times its fitting maximum and be multiplied up in the interactions;
- lags: B-splines in log(1 + l) with knots at the scale limits 5 and 20 days (SPEC-§2.1-07) plus further
  integer-day knots in the widest log gaps; degree 1 for q = 4 (the two limits already use every knot), else 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

SCALE_LIMITS = (5, 20)  # REQ: SPEC-§2.1-07 — 1~5, 5~20, 20~120 days
VALUE_DEGREE = 3
MIN_SCALE = 0.3         # floor on the pooled std of z, so rare events are not blown up
DEFAULT_GROUPS = Path(__file__).resolve().parents[3] / "configs" / "tchin_groups.yaml"


def bspline(x: Tensor, knots: Tensor, degree: int) -> Tensor:
    """(..., n_basis) B-spline values on an open knot vector; x is clamped to its range. Differentiable in x."""
    t = knots
    x = x.clamp(t[0], t[-1]).unsqueeze(-1)
    last = int(torch.nonzero(t < t[-1]).max())  # the last non-empty interval is closed on the right
    left, right = t[:-1], t[1:]
    closed = torch.zeros(len(t) - 1, dtype=torch.bool, device=t.device)
    closed[last] = True
    b = (((x >= left) & (x < right)) | (closed & (x >= right))).to(x.dtype)
    for k in range(1, degree + 1):
        d1, d2 = t[k:-1] - t[: -k - 1], t[k + 1 :] - t[1:-k]
        w1 = torch.where(d1 > 0, (x - t[: -k - 1]) / torch.where(d1 > 0, d1, 1.0), 0.0)
        w2 = torch.where(d2 > 0, (t[k + 1 :] - x) / torch.where(d2 > 0, d2, 1.0), 0.0)
        b = w1 * b[..., :-1] + w2 * b[..., 1:]
    return b


def _open_knots(lo: float, hi: float, interior, degree: int) -> np.ndarray:
    return np.concatenate([np.full(degree + 1, lo), np.asarray(interior, float), np.full(degree + 1, hi)])


def lag_knots(lookback: int, q: int) -> tuple[list[int], int]:
    """(interior knots in days, degree) of the q-dimensional lag basis."""
    degree = 1 if q == 4 else 3
    need = q - degree - 1
    knots = [s for s in SCALE_LIMITS if s < lookback]
    if need < len(knots):
        raise ValueError(f"q={q} is too small to hold the scale limits {knots}")
    while len(knots) < need:
        pts = [1, *sorted(knots), lookback]
        gaps = [(np.log(b / a), a, b) for a, b in zip(pts, pts[1:], strict=False) if b - a >= 2]
        if not gaps:
            raise ValueError(f"q={q} is too large for L={lookback}")
        _, a, b = max(gaps)
        knots.append(int(min(max(round(np.sqrt(a * b)), a + 1), b - 1)))
    return sorted(knots), degree


def lag_basis(lookback: int, q: int) -> tuple[Tensor, Tensor]:
    """(psi [L, q] with unit-norm columns, the norms of the raw B-spline columns)."""
    knots, degree = lag_knots(lookback, q)
    kv = torch.tensor(_open_knots(0.0, np.log(lookback), np.log(knots), degree), dtype=torch.float64)
    raw = bspline(torch.log(torch.arange(1, lookback + 1, dtype=torch.float64)), kv, degree)
    norm = raw.norm(dim=0)
    return raw / norm, norm


@dataclass(frozen=True)
class GroupLayout:
    """Which feature belongs to which variable group, and which context groups a group masks."""

    names: tuple[str, ...]
    feature_group: np.ndarray   # (d,) group index of each feature column
    is_value: np.ndarray        # (d,) True: spline basis; False: linear (mask, age)
    context: tuple[int, ...]    # group indices in the regime context
    masked_by: dict[int, frozenset[int]]  # group -> context groups to drop when it is in the interaction

    @property
    def p(self) -> int:
        return len(self.names)


def load_layout(columns: list[str], path: str | Path = DEFAULT_GROUPS) -> GroupLayout:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = tuple(cfg["groups"])
    owner = {}
    for i, g in enumerate(names):
        for stem in cfg["groups"][g]:
            if stem in owner:
                raise ValueError(f"{stem} is in two groups")
            owner[stem] = i
    stems = [c.split("__")[0] for c in columns]
    unknown = sorted({s for s in stems if s not in owner})
    if unknown:
        raise ValueError(f"feature columns without a group in {path}: {unknown}")
    fg = np.array([owner[s] for s in stems])
    empty = [names[i] for i in range(len(names)) if i not in set(fg.tolist())]
    if empty:
        raise ValueError(f"groups without a feature column: {empty}")
    at = {g: i for i, g in enumerate(names)}
    context = tuple(at[g] for g in cfg["context_groups"])
    related = {at[g]: {at[r] for r in rs} for g, rs in (cfg.get("related_context") or {}).items()}
    masked_by = {i: frozenset({i} | related.get(i, set())) for i in range(len(names))}
    is_value = np.array([not c.endswith(("__mask", "__age")) for c in columns])
    return GroupLayout(names, fg, is_value, context, masked_by)


@dataclass
class TemporalBasis:
    """Fold-fitted fixed basis. ``day_values`` -> day cache [n, C]; ``project`` -> z [n, C, q]."""

    layout: GroupLayout
    lookback: int
    psi: Tensor                 # [L, q]
    psi_norm: Tensor            # [q]
    knots: dict[int, Tensor]    # value feature -> knot vector
    column_feature: Tensor      # [C] feature index of each basis column
    column_group: Tensor        # [C] group index of each basis column
    v_mean: Tensor
    v_scale: Tensor
    z_mean: Tensor | None = None
    z_scale: Tensor | None = None
    z_lo: Tensor | None = None  # range of the normalized z on the fitting rows
    z_hi: Tensor | None = None

    @property
    def q(self) -> int:
        return self.psi.shape[1]

    @classmethod
    def fit(cls, X: Tensor, missing: Tensor, fit_rows: Tensor, layout: GroupLayout, lookback: int, q: int,
            d_b: int = 8) -> tuple[TemporalBasis, Tensor]:
        """Fit on ``fit_rows`` of the standardized, winsorized X [n, d]; returns (basis, z [n, C, q])."""
        self = cls.fit_values(X, missing, fit_rows, layout, lookback, q, d_b)
        z = self._convolve(self.day_values(X, missing))
        return self, self.fit_paths(z, fit_rows[fit_rows >= lookback - 1])

    @classmethod
    def fit_values(cls, X: Tensor, missing: Tensor, fit_rows: Tensor, layout: GroupLayout, lookback: int, q: int,
                   d_b: int = 8) -> TemporalBasis:
        """Knots, centers and scales of the day values. Rows need no time order here."""
        dev = X.device
        psi, norm = lag_basis(lookback, q)
        knots, feats = {}, []
        for j in range(X.shape[1]):
            v = X[fit_rows, j][~missing[fit_rows, j]].double().cpu().numpy()
            if v.size == 0 or v.max() - v.min() < 1e-9:
                continue  # constant or unobserved on the fitting rows: no information
            if layout.is_value[j]:
                n_int = d_b - VALUE_DEGREE - 1
                lo, hi = v.min(), v.max()
                inner = np.unique(np.quantile(v, np.linspace(0, 1, n_int + 2)[1:-1]))
                inner = inner[(inner > lo + 1e-6 * (hi - lo)) & (inner < hi - 1e-6 * (hi - lo))]
                if len(inner) < n_int:  # ties at the quantiles: uniform knots
                    inner = np.linspace(lo, hi, n_int + 2)[1:-1]
                knots[j] = torch.tensor(_open_knots(lo, hi, inner, VALUE_DEGREE), dtype=X.dtype, device=dev)
                feats += [j] * d_b
            else:
                feats.append(j)
        cf = torch.tensor(feats, device=dev)
        self = cls(layout, lookback, psi.to(dev, X.dtype), norm.to(dev, X.dtype), knots, cf,
                   torch.as_tensor(layout.feature_group, device=dev)[cf],
                   torch.zeros(len(feats), device=dev, dtype=X.dtype),
                   torch.ones(len(feats), device=dev, dtype=X.dtype))
        raw = self._raw(X[fit_rows])
        ok = (~missing[fit_rows][:, cf]).to(X.dtype)
        n = ok.sum(0).clamp(min=1)
        self.v_mean = (raw * ok).sum(0) / n
        self.v_scale = self._pooled(((raw - self.v_mean).square() * ok).sum(0) / n).clamp(min=1e-3)
        return self

    def fit_paths(self, z: Tensor, full: Tensor) -> Tensor:
        """Center and scale of the paths from the rows ``full`` (complete windows); returns the normalized z."""
        self.z_mean = z[full].mean(0)
        self.z_scale = self._pooled(z[full].var(0, unbiased=False)).clamp(min=MIN_SCALE)
        fitted = (z[full] - self.z_mean) / self.z_scale
        self.z_lo, self.z_hi = fitted.amin(0), fitted.amax(0)
        return self._normalize(z)

    def _normalize(self, z: Tensor) -> Tensor:
        return ((z - self.z_mean) / self.z_scale).clamp(self.z_lo, self.z_hi)

    @staticmethod
    def concat(first: TemporalBasis, second: TemporalBasis, layout: GroupLayout) -> TemporalBasis:
        """One basis over the features of ``first`` followed by those of ``second`` (``layout`` covers both)."""
        k = len(first.layout.feature_group)
        cf = torch.cat([first.column_feature, second.column_feature + k])
        return TemporalBasis(
            layout, first.lookback, first.psi, first.psi_norm,
            {**first.knots, **{j + k: v for j, v in second.knots.items()}}, cf,
            torch.as_tensor(layout.feature_group, device=cf.device)[cf],
            *(torch.cat([getattr(first, n), getattr(second, n)]) 
              for n in ("v_mean", "v_scale", "z_mean", "z_scale", "z_lo", "z_hi")))

    def _pooled(self, var: Tensor) -> Tensor:
        """RMS std over the basis columns of each feature, broadcast back to the columns."""
        d = len(self.layout.feature_group)
        tot = torch.zeros((d, *var.shape[1:]), device=var.device, dtype=var.dtype)
        tot = tot.index_add(0, self.column_feature, var)
        cnt = torch.bincount(self.column_feature, minlength=d).clamp(min=1).to(var.dtype)
        return (tot / cnt.reshape(-1, *[1] * (var.dim() - 1))).sqrt()[self.column_feature]

    def _raw(self, X: Tensor) -> Tensor:
        parts = []
        for j in torch.unique_consecutive(self.column_feature).tolist():
            parts.append(bspline(X[..., j], self.knots[j], VALUE_DEGREE) if j in self.knots else X[..., j : j + 1])
        return torch.cat(parts, dim=-1)

    def day_values(self, X: Tensor, missing: Tensor) -> Tensor:
        """Centered value basis b~ per day, [..., C]; missing values are 0."""
        v = (self._raw(X) - self.v_mean) / self.v_scale
        return torch.where(missing[..., self.column_feature], torch.zeros_like(v), v)

    def _convolve(self, V: Tensor) -> Tensor:
        """[n, C] -> [n, C, q]; row t uses rows t-L+1..t only. Rows without a full window are NaN."""
        n, c = V.shape
        out = torch.full((n, c, self.q), float("nan"), device=V.device, dtype=V.dtype)
        if n >= self.lookback:
            kernel = self.psi.flip(0).T.unsqueeze(1)  # conv1d correlates: position 0 is the oldest day
            z = torch.nn.functional.conv1d(V.T.unsqueeze(1), kernel)  # [C, q, n-L+1]
            out[self.lookback - 1 :] = z.permute(2, 0, 1)
        return out

    def project(self, X: Tensor, missing: Tensor) -> Tensor:
        """z for every day of a contiguous block (cached path)."""
        return self._normalize(self._convolve(self.day_values(X, missing)))

    def project_windows(self, W: Tensor, missing: Tensor) -> Tensor:
        """z from explicit windows [B, L, d] (oldest day first); differentiable in W within the fitted range."""
        z = torch.einsum("blc,la->bca", self.day_values(W, missing), self.psi.flip(0))
        return self._normalize(z)

    def lag_coefficients(self, W: Tensor) -> Tensor:
        """Coefficients [C, q, R] of the raw (un-normalized) lag B-splines, for the lag smoothness penalty."""
        return W / self.z_scale.unsqueeze(-1) / self.psi_norm[None, :, None]
