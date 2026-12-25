"""Inputs of RA-TCHIN: exact shortcuts z, lag-basis coordinates u, market summary, group tokens (RA-SPEC §3, §5.1).

Every fitted quantity (winsor bounds, scales, imputation) comes from the rows named by ``fit_end`` only.
Row t uses days <= t. All 33 groups and all 223 columns enter the tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from src.tchin.model.temporal_basis import GroupLayout, load_layout
from src.tchin.models.baselines.base import prepare_X
from src.tchin.ra import basis as rb
from src.tchin.ra.shortcuts import MARKET, SECTOR, TARGET, anchor, rolling, shortcuts, standardize  # noqa: F401

SLOT_ROLES = ("value", "value_mask", "level", "mask", "age", "vol", "vol_vmask", "vol_mask", "vol_age")
PRIMARY = {"samsung": "kr_005930_close", "ust_2y10y": "rate_us_10y_ust"}
TOKENS = {"patch5": ((5, 24),), "daily": ((1, 120),), "recent": ((5, 23), (1, 5))}  # each covers L = 120


def stem(col: str) -> str:
    return col.split("__")[0]


def slot_table(columns: list[str], layout: GroupLayout) -> tuple[np.ndarray, list[str]]:
    """[p, S] column index per group slot (-1 = padding) and the representative return column per group.

    The first slots have the same meaning in every group, so one projection can be shared.
    """
    at = {c: i for i, c in enumerate(columns)}
    rows, rep = [], []
    for j, g in enumerate(layout.names):
        cols = [columns[i] for i in np.flatnonzero(layout.feature_group == j)]
        main = PRIMARY.get(g) or next(s for s in dict.fromkeys(map(stem, cols)) if not s.endswith("_volume"))
        vol = main.rsplit("_", 1)[0] + "_volume"
        kind = "__diff" if main + "__diff" in at else "__ret"
        want = [main + kind, main + kind + "__mask", main, main + "__mask", main + "__age",
                vol + "__dvol", vol + "__dvol__mask", vol + "__mask", vol + "__age"]
        used = [c if c in cols else None for c in want]
        rest = [c for c in cols if c not in want]
        rows.append([at[c] if c else -1 for c in used] + [at[c] for c in rest])
        rep.append(main + kind)
    s = max(map(len, rows))
    table = np.array([r + [-1] * (s - len(r)) for r in rows])
    if sorted(table[table >= 0]) != list(range(len(columns))):
        raise ValueError("a feature column is missing from the group slots")
    return table, rep


def series_layout(series: dict[str, str], columns: list[str]) -> tuple[list[str], GroupLayout, np.ndarray]:
    """(used columns, layout, slots) when every named input series is a variable of its own (reduced inputs)."""
    # REQ: SPEC-§1-04 — the config counts the variable groups; p here is the number of input series
    names, used, rows = tuple(series), [], []
    for col in series.values():
        if col not in columns:
            raise ValueError(f"input series {col} is not in the snapshot")
        base = col if col + "__mask" in columns else stem(col)
        cols = [c for c in (col, base + "__mask", stem(col) + "__age") if c in columns]
        rows.append([used.index(c) if c in used else used.append(c) or len(used) - 1 for c in cols])
    width = max(map(len, rows))
    owner = [next(j for j, r in enumerate(rows) if i in r) for i in range(len(used))]
    layout = GroupLayout(names, np.array(owner), np.array([not c.endswith(("__mask", "__age")) for c in used]), (),
                         {j: frozenset({j}) for j in range(len(names))})
    return used, layout, np.array([r + [-1] * (width - len(r)) for r in rows])


@dataclass
class StageData:
    """Inputs of every day for one fitting segment, on the training device."""

    z: Tensor            # [n, Z]
    u: dict[int, Tensor]  # R -> [n, p, R]
    market: Tensor       # [n, K]
    tokens: dict[int, Tensor]  # days per token -> [n, p, S * days], row t = the token that ends on day t
    token_ok: dict[int, Tensor]  # days per token -> [n, p]
    z_names: list[str]
    valid_fraction: np.ndarray

    def batch(self, idx: Tensor, r: int, patches=None) -> tuple:
        """idx [...]: origins. Token axis goes from the oldest to the newest day of the window."""
        base = (self.z[idx], self.u[r][idx], self.market[idx])
        if not patches:
            return base
        parts, oks, end = [], [], 0
        for days, count in reversed(patches):
            off = torch.arange(count - 1, -1, -1, device=idx.device) * days + end
            rows = idx.unsqueeze(-1) - off
            parts.insert(0, self.tokens[days][rows])
            oks.insert(0, self.token_ok[days][rows])
            end += days * count
        return *base, tuple(parts), torch.cat(oks, dim=-2)


class Inputs:
    """Fold-independent raw inputs; ``stage`` fits every transform on rows [0, fit_end)."""

    def __init__(self, frame: pd.DataFrame, columns: list[str], lookback: int = 120, device: str = "cuda",
                 series: dict[str, str] | None = None):
        self.raw_z = shortcuts(frame, columns)
        if series:
            columns, self.layout, self.slots = series_layout(series, columns)
            self.rep = list(series.values())
        else:
            self.layout = load_layout(columns)
            self.slots, self.rep = slot_table(columns, self.layout)
        self.frame, self.columns, self.lookback, self.device = frame, columns, lookback, device
        self.rep_at = [columns.index(c) for c in self.rep]
        mask_of = {c: c + "__mask" for c in columns if c + "__mask" in columns}
        miss = frame[list(columns)].isna().to_numpy()
        for c, m in mask_of.items():
            miss[:, columns.index(c)] |= frame[m].to_numpy(float) > 0
        self.missing = miss
        values = np.array([not c.endswith(("__mask", "__age")) for c in columns])
        self.group_ok = np.column_stack([
            (~miss[:, [i for i in s if i >= 0 and values[i]]]).any(1) for s in self.slots])

    @property
    def p(self) -> int:
        return self.layout.p

    def stage(self, fit_end: int, rs=(4, 8), token_days=(), fit_start: int = 0) -> StageData:
        # REQ: RA-SPEC-§3 — scaling, winsorization, basis scale and imputation from the fitting rows only
        X = prepare_X(self.frame, train_index=self.frame.index[fit_start:fit_end], feature_columns=self.columns)
        x = X.to_numpy(np.float32)
        fit = slice(max(self.lookback - 1, fit_start), fit_end)
        ret, seen = x[:, self.rep_at].astype(float), ~self.missing[:, self.rep_at]
        us = {}
        for r in set(rs) | {4}:
            u = rb.project(ret, seen, rb.box_basis(self.lookback, r))
            flat = u.reshape(len(u), -1)
            us[r] = standardize(np.nan_to_num(flat), fit).reshape(u.shape)  # one unit for sums and means
        ctx = list(self.layout.context)
        level = [self.columns.index(c) for c in ("index_vix_close", "kr_005930__rv20")
                 if c in self.columns]
        market = np.column_stack([us[4][:, ctx, 2], x[:, level]])
        to = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=self.device)  # noqa: E731
        tokens, oks = {}, {}
        if token_days:
            padded = np.concatenate([x, np.zeros((len(x), 1), np.float32)], axis=1)
            day = to(padded[:, self.slots])  # [n, p, S]
            ok = to(self.group_ok, torch.bool)
            for k in token_days:
                parts, any_ok = [], torch.zeros_like(ok)
                for lag in range(k - 1, -1, -1):  # order inside the patch: oldest day first
                    s = torch.zeros_like(day)
                    s[lag:] = day[: len(day) - lag]
                    o = torch.zeros_like(ok)
                    o[lag:] = ok[: len(ok) - lag]
                    parts.append(s)
                    any_ok |= o
                tokens[k], oks[k] = torch.cat(parts, dim=-1), any_ok
        frac = pd.DataFrame(seen).mean(axis=1).rolling(self.lookback, min_periods=1).mean().to_numpy()
        return StageData(to(standardize(self.raw_z.to_numpy(float), fit)), {r: to(a) for r, a in us.items()},
                         to(market), tokens, oks, list(self.raw_z.columns), frac)
