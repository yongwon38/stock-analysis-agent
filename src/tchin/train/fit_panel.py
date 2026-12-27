"""T-CHIN trained on many stocks at once: F_theta(X_{a,t}, e_a, h).

# REQ: SPEC-§7-01, SPEC-§7-04, SPEC-§7-05, SPEC-§7-06, SPEC-§1.2-06, SPEC-§1.2-07, PAPER-§2.2-05, SPEC-§8.1-02

A row is (stock, day). Its input is the stock's own columns plus the market columns of that day, so the market
basis is computed once per day and the own basis per stock. Training rows are the rows of the stocks that were
members in that year (``ranks``: value traded in the year before), under the same calendar masks for all stocks.
With one stock and ``asset_dim`` 0 this is ``fit_tchin`` exactly (tested).

Choices the source leaves open:
- own columns are winsorized and standardized over the pooled training rows, the market columns over the days;
- labels are standardized per stock and horizon with the mean and std of its own past labels, shrunk toward the
  pooled values with weight n / (n + SHRINK_ROWS); a holdout stock's past labels are used here and nowhere else;
- early stopping and config choice use the target stock's search segment, as in the single-stock runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from src.tchin.data.panel_dataset import MAX_RANK, TARGET_SYMBOL
from src.tchin.model.heads import degrees_of_freedom
from src.tchin.model.interactions import TCHIN
from src.tchin.model.temporal_basis import MIN_SCALE, GroupLayout, TemporalBasis
from src.tchin.models.baselines.base import prepare_X
from src.tchin.train import manifest as mf
from src.tchin.train.fit import N_REFERENCE, _start_at_unconditional, horizon_forecast, optimize, split_params

SHRINK_ROWS = 250
CHUNK = 32768
N_START = 20000  # evenly spaced rows for the start values (a numerical t fit; slow on all rows)


@dataclass
class PanelStore:
    """Rows of all stocks, stock by stock, days ascending without gaps."""

    symbols: list[str]
    start: np.ndarray        # [S + 1] row offsets
    day: np.ndarray          # [N] position in the common calendar
    own: pd.DataFrame        # [N, d_own] raw own columns
    y: np.ndarray            # [N, H]
    stock: np.ndarray        # [N]
    rank_train: np.ndarray   # [N] rank of the row's year; the target is 0; inf = not trainable or not ranked
    rank: np.ndarray         # [N] rank among all stocks; inf = not ranked
    sector: np.ndarray       # [S]
    holdout: np.ndarray      # [S]
    n_sectors: int

    @property
    def target(self) -> int:
        return self.symbols.index(TARGET_SYMBOL)


def make_store(table: pd.DataFrame, ranks: pd.DataFrame, assets: dict, n_sectors: int, own_columns: list[str],
               dates: pd.DatetimeIndex, horizons) -> PanelStore:
    table = table.reset_index(drop=True)
    symbols = list(pd.unique(table["symbol"]))
    stock = pd.Index(symbols).get_indexer(table["symbol"])
    day = pd.DatetimeIndex(dates).get_indexer(pd.DatetimeIndex(table["trade_date"]))
    step = np.diff(day)
    if (day < 0).any() or (np.diff(stock) < 0).any() or (step[np.diff(stock) == 0] != 1).any():
        raise ValueError("panel rows must be grouped by stock and gap-free on the common calendar")
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(table["trade_date"]).year, table["symbol"]])
    r = ranks.set_index(["year", "symbol"]).reindex(key)
    rank_train = r["rank_train"].fillna(np.inf).to_numpy(float, copy=True)
    rank_train[stock == symbols.index(TARGET_SYMBOL)] = 0  # the target is trained on every day, 2000 included
    hold = np.array([assets[s]["holdout"] for s in symbols])
    if np.isfinite(rank_train[hold[stock]]).any():
        raise ValueError("a holdout stock has a training rank")
    return PanelStore(symbols, np.append(np.flatnonzero(np.r_[True, np.diff(stock) > 0]), len(stock)), day,
                      table[own_columns], table[[f"y_h{h}" for h in horizons]].to_numpy(float), stock, rank_train,
                      r["rank"].fillna(np.inf).to_numpy(float), np.array([assets[s]["sector"] for s in symbols]),
                      hold, n_sectors)


def load_store(panel: str, snapshot: dict, own_columns: list[str], dates: pd.DatetimeIndex, horizons,
               data_root: Path) -> tuple[PanelStore, dict]:
    """The files of ``panel_dataset``, checked against their manifest; also returns the hashes for the run."""
    man_path = data_root / "manifests" / f"{panel}_train.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man["snapshot"] != snapshot["version"]:
        raise ValueError(f"panel {panel} was built on {man['snapshot']}, not {snapshot['version']}")
    files = {k: data_root / "clean" / panel / f"{k}.parquet" for k in ("own", "ranks")}
    for k, path in files.items():
        if mf.sha256_file(path) != man[f"{k}_sha256"]:
            raise ValueError(f"sha256 mismatch for {path}")
    store = make_store(pd.read_parquet(files["own"]), pd.read_parquet(files["ranks"]), man["assets"],
                       man["n_sectors"], own_columns, dates, horizons)
    return store, {"version": panel, "own_sha256": man["own_sha256"], "ranks_sha256": man["ranks_sha256"],
                   "raw_sha256": man["raw_sha256"]}


@dataclass
class PanelFit:
    model: TCHIN
    basis: TemporalBasis
    z_own: Tensor        # [K, C_own, q] kept rows only
    z_day: Tensor        # [D, C_shared, q]
    day: Tensor          # [K]
    asset: Tensor        # [K] trained-asset index, -1 = not trained on
    sector: Tensor       # [K]
    ref_rows: Tensor
    row: np.ndarray      # [K] store row of each kept row
    y_mean: np.ndarray   # [K, H] per-stock label mean and std
    y_std: np.ndarray
    start: tuple[np.ndarray, np.ndarray]  # (scale, df) of step 0: the unconditional Student-t, the benchmark
    best_step: list[int] = field(default_factory=list)  # as in ``TchinFit``
    steps_run: int = 0
    stopped_early: list[bool] = field(default_factory=list)
    val_curve: list[list[float]] = field(default_factory=list)
    states: dict[int, dict] = field(default_factory=dict)

    def _z(self, rows: Tensor) -> Tensor:
        return torch.cat([self.z_own[rows], self.z_day[self.day[rows]]], dim=1)

    def inputs(self, rows: Tensor):
        z_ref = self._z(self.ref_rows) if len(self.model.gates) else None
        return self._z(rows), z_ref, None, None, (self.asset[rows], self.sector[rows])

    @torch.no_grad()
    def forecast(self, at: np.ndarray, batch: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(loc [n, H], scale [n, H], df [H]) in label units for the kept rows ``at``."""
        self.model.eval()
        loc, scale, df = horizon_forecast(self, torch.as_tensor(at, device=self.z_own.device), batch)
        return self.y_mean[at] + self.y_std[at] * loc, self.y_std[at] * scale, df


def _label_stats(s: PanelStore, y: np.ndarray, pool_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[S, H] mean and std of the standardization; ``y`` is NaN wherever a label may not be used."""
    pm, ps = np.nanmean(y[pool_rows], axis=0), np.nanstd(y[pool_rows], axis=0)
    ps = np.where(ps > 0, ps, 1.0)
    mean, std = np.tile(pm, (len(s.symbols), 1)), np.tile(ps, (len(s.symbols), 1))
    for a in range(len(s.symbols)):
        for h in range(y.shape[1]):
            v = y[s.start[a] : s.start[a + 1], h]
            v = v[np.isfinite(v)]
            if len(v) < 20 or v.std() <= 0:
                continue
            w = len(v) / (len(v) + SHRINK_ROWS)
            mean[a, h] = w * v.mean() + (1 - w) * pm[h]
            std[a, h] = np.exp(w * np.log(v.std()) + (1 - w) * np.log(ps[h]))
    return mean, std


@torch.no_grad()
def _normalize_paths(basis: TemporalBasis, z: Tensor, fit: Tensor) -> None:
    """``TemporalBasis.fit_paths`` in chunks and in place (z can take a third of the GPU)."""
    parts = torch.nonzero(fit).squeeze(1).split(CHUNK)
    n = sum(len(p) for p in parts)
    mean = sum(z[p].double().sum(0) for p in parts) / n
    var = sum((z[p].double() - mean).square().sum(0) for p in parts) / n
    basis.z_mean = mean.to(z.dtype)
    basis.z_scale = basis._pooled(var.to(z.dtype)).clamp(min=MIN_SCALE)
    for i in range(0, len(z), CHUNK):
        z[i : i + CHUNK].sub_(basis.z_mean).div_(basis.z_scale)
    basis.z_lo = torch.stack([z[p].amin(0) for p in parts]).amin(0)
    basis.z_hi = torch.stack([z[p].amax(0) for p in parts]).amax(0)
    for i in range(0, len(z), CHUNK):
        torch.clamp(z[i : i + CHUNK], basis.z_lo, basis.z_hi, out=z[i : i + CHUNK])


def _sub_layout(layout: GroupLayout, part: slice) -> GroupLayout:
    return GroupLayout(layout.names, layout.feature_group[part], layout.is_value[part], layout.context,
                       layout.masked_by)


def fit_panel(s: PanelStore, X_day: np.ndarray, missing_day: np.ndarray, layout: GroupLayout, fit_mask: np.ndarray,
              val_mask: np.ndarray | None, basis_end: int, end: int, params: dict, device: torch.device,
              steps: list[int] | None = None, common: bool = False, exclude: tuple[str, ...] = ()) -> PanelFit:
    """``layout`` covers the own columns followed by the market columns ``X_day`` [D, d] (already standardized).

    ``fit_mask`` / ``val_mask`` [D, H]: days whose label may be fitted / scored. Days before ``basis_end`` fit
    every statistic; rows up to ``end`` are kept for the target and, in a refit (no ``val_mask``), from
    ``basis_end`` on also for members and holdouts, to be forecast.

    ``common`` (src/tchin/gl): one label mean and std for all stocks, each day weight one, and early stopping on the
    search labels of all members instead of the target's. The stocks in ``exclude`` give no training row, no statistic and
    no search label.
    """
    params = dict(params)
    n_stocks = int(params.pop("panel_n"))
    if not 1 <= n_stocks <= MAX_RANK:
        raise ValueError(f"panel_n must be in 1..{MAX_RANK}")
    tc, cc, lam = split_params(params)
    if cc.encoder != "basis":
        raise ValueError("the panel supports the basis encoder only")
    torch.manual_seed(tc.seed)
    rng = torch.Generator().manual_seed(tc.seed)

    in_time = s.day < end
    past = s.day < basis_end
    member = s.rank_train <= (n_stocks if n_stocks > 1 else 0)
    if exclude:
        member &= ~np.isin(s.stock, [s.symbols.index(q) for q in exclude])
    is_target = s.stock == s.target
    full = np.arange(len(s.day)) - s.start[s.stock] >= tc.lookback - 1
    train_rows = member & past
    searched = member & ~past if common and val_mask is not None else np.zeros(len(s.day), bool)
    ahead = (val_mask is None) & in_time & ~past & (member | (s.holdout[s.stock] & (s.rank <= MAX_RANK)))
    kept = np.flatnonzero(full & in_time & (train_rows | is_target | ahead | searched))
    used = np.unique(s.stock[kept])

    # own columns: statistics from the pooled training rows only
    rows = np.flatnonzero(np.isin(s.stock, used) & in_time)
    frame = s.own.iloc[rows].reset_index(drop=True)
    at_fit = np.flatnonzero(train_rows[rows])
    X = torch.as_tensor(prepare_X(frame, train_index=frame.index[at_fit], feature_columns=list(frame.columns))
                        .to_numpy(np.float32), device=device)
    miss = torch.as_tensor(frame.isna().to_numpy(copy=True), device=device)
    k = X.shape[1]
    own = TemporalBasis.fit_values(X, miss, torch.as_tensor(at_fit, device=device), _sub_layout(layout, slice(k)),
                                   tc.lookback, tc.q, tc.d_b)
    z = torch.empty((len(kept), len(own.column_feature), tc.q), device=device)
    local = np.full(len(s.day), -1)
    local[rows] = np.arange(len(rows))
    for a in used:
        r = local[s.start[a] : s.start[a + 1]]
        r = r[r >= 0]
        dest = np.flatnonzero(s.stock[kept] == a)
        block = own._convolve(own.day_values(X[r[0] : r[-1] + 1], miss[r[0] : r[-1] + 1]))
        z[torch.as_tensor(dest, device=device)] = block[torch.as_tensor(local[kept[dest]] - r[0], device=device)]
    del X, miss
    _normalize_paths(own, z, torch.as_tensor(train_rows[kept], device=device))

    shared, z_day = TemporalBasis.fit(torch.as_tensor(X_day[:end], dtype=torch.float32, device=device),
                                      torch.as_tensor(missing_day[:end], device=device),
                                      torch.arange(basis_end, device=device), _sub_layout(layout, slice(k, None)),
                                      tc.lookback, tc.q, tc.d_b)
    basis = TemporalBasis.concat(own, shared, layout)

    y_fit = np.where(fit_mask[s.day] & full[:, None], s.y, np.nan)
    pool = member & np.isfinite(y_fit).any(axis=1)
    mean, std = _label_stats(s, y_fit, pool)
    if common:
        mean[:], std[:] = np.nanmean(y_fit[pool], axis=0), np.nanstd(y_fit[pool], axis=0)
    elif n_stocks == 1:  # the pool is the target itself
        mean[s.target], std[s.target] = np.nanmean(y_fit[pool], axis=0), np.nanstd(y_fit[pool], axis=0)

    def side(y: np.ndarray, use: np.ndarray):
        at = np.flatnonzero(use[kept])
        r = kept[at]
        return (torch.as_tensor(at, device=device),
                torch.as_tensor((y[r] - mean[s.stock[r]]) / std[s.stock[r]], dtype=torch.float32, device=device))

    at, yt = side(y_fit, pool)
    trained = np.unique(s.stock[pool])
    index = np.full(len(s.symbols), -1)
    index[trained] = np.arange(len(trained))
    model = TCHIN(basis, s.y.shape[1], cc, len(trained), s.n_sectors)

    def spaced(n: int) -> Tensor:
        return torch.linspace(0, len(at) - 1, min(n, len(at)), device=device, dtype=torch.float64).round().long()

    _start_at_unconditional(model, yt[spaced(N_START)])
    ref = at[spaced(N_REFERENCE)]
    out = PanelFit(model, basis, z, z_day, *(torch.as_tensor(v, device=device) for v in (
        s.day[kept], index[s.stock[kept]], s.sector[s.stock[kept]])), ref, kept, mean[s.stock[kept]],
        std[s.stock[kept]], (model.bias["s"].detach().exp().double().cpu().numpy(),
                             degrees_of_freedom(model.raw_df.detach()).double().cpu().numpy()))
    val = None
    if val_mask is not None:
        y_val = np.where(val_mask[s.day], s.y, np.nan)
        val = side(y_val, (member if common else is_target) & np.isfinite(y_val).any(axis=1))
    weight = None
    if common:
        def per_day(at: Tensor, labels: Tensor) -> Tensor:
            """1 / labelled stocks of the day, per horizon."""
            d, ok = out.day[at], torch.isfinite(labels).to(labels.dtype)
            return 1 / torch.zeros((len(z_day), ok.shape[1]), device=device).index_add(0, d, ok)[d].clamp(min=1)

        weight = (per_day(at, yt), None if val is None else per_day(*val))
    return optimize(out, at, yt, val, tc, lam, rng, steps, weight)
