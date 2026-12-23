import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from src.tchin.data import dataset as ds
from src.tchin.data.features import (
    EXCLUDED_SUFFIXES,
    change_kind,
    load_features_config,
    make_features,
    make_targets,
    observation_change,
    roll_dates,
    select_feature_columns,
)
from src.tchin.data.point_in_time import align_point_in_time, load_contract
from src.tchin.data.source import SourceUnavailable

# Frozen list rebuilt from design §4 (kept + added, minus excluded), NOT copied from the yaml.
DESIGN_COLUMNS = (
    # Samsung (OHLCV), SK hynix
    ["kr_005930_open", "kr_005930_high", "kr_005930_low", "kr_005930_close", "kr_005930_volume"]
    + ["kr_000660_close", "kr_000660_volume"]
    # NVDA, TSMC, ASML, Apple, Micron, AMD
    + [f"us_{t}_{f}" for t in ("nvda", "tsm", "asml", "aapl", "mu", "amd") for f in ("close", "volume")]
    # industry ETFs SOXX/SMH/SOXL, market ETFs SPY/QQQ
    + [f"us_{t}_{f}" for t in ("soxx", "smh", "soxl", "spy", "qqq") for f in ("close", "volume")]
    # indexes
    + ["index_kospi_close", "index_kosdaq_close", "index_kospi200_close", "index_sp500_close",
       "index_nasdaq100_close", "index_dow_close", "index_sox_close", "index_vix_close"]
    # KOSPI200 night futures
    + [f"futures_kospi200_night_{f}" for f in ("open", "high", "low", "close", "volume")]
    # FX (5 + DXY), commodities (5)
    + ["fx_usd_krw_close", "fx_jpy_krw_close", "fx_usd_jpy_close", "fx_eur_usd_close", "fx_cny_krw_close",
       "fx_dxy_close"]
    + [f"commodity_{c}_close" for c in ("wti", "brent", "gold", "copper", "natural_gas")]
    # rates (US 10y/30y, Treasury 2y/10y/spread, KR), derived volatility.
    # Fear & Greed is excluded by DEVIATIONS.md (SPEC-§1.1-05 / PAPER-§2.1-10, approved 2026-12-23).
    + ["rate_us_10y", "rate_us_30y", "rate_us_2y_ust", "rate_us_10y_ust", "rate_us_2y_10y_spread_ust"]
    + ["rate_kr_3y", "rate_kr_5y", "rate_kr_10y", "rate_kr_3y_10y_spread"]
    + ["risk_usd_krw_volatility_20d", "risk_kospi_volatility_20d", "risk_sp500_volatility_20d"]
)


def _sessions(start, n):
    import exchange_calendars as xcals
    s = xcals.get_calendar("XKRX", start="2000-01-01").sessions
    return s[s >= pd.Timestamp(start)][:n].tz_localize(None).astype("datetime64[ns]")


def _days(n, start="2024-03-04"):
    return _sessions(start, n)


def _raw_frame(n=70):
    idx = _days(n)
    rng = np.random.default_rng(0)
    close = 50000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    raw = pd.DataFrame(
        {
            "kr_005930_open": close * 0.99,
            "kr_005930_high": close * 1.02,
            "kr_005930_low": close * 0.98,
            "kr_005930_close": close,
            "kr_005930_volume": rng.integers(1_000_000, 2_000_000, n).astype(float),
            "us_nvda_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
            "fx_usd_krw_close": 1300 * np.exp(np.cumsum(rng.normal(0, 0.003, n))),
            "rate_kr_3y": np.nan,
        },
        index=pd.DatetimeIndex(idx, name="trade_date"),
    )
    return raw


def _fake_reader(raw):
    def reader(database_url, columns):
        return raw[[c for c in columns if c in raw.columns]]
    return reader


# --- targets ---------------------------------------------------------------

def test_target_formula():
    y = make_targets(pd.Series([100.0, 110.0, 121.0]), [1, 5])
    assert list(y.columns) == ["y_h1", "y_h5"]
    expected = [math.log(1.1), math.log(1.1), float("nan")]
    assert np.allclose(y["y_h1"].to_numpy(), expected, equal_nan=True)
    assert y["y_h5"].isna().all()


def test_target_uses_future_only_through_label():
    close = pd.Series(np.arange(1.0, 200.0))
    y = make_targets(close, [1, 5, 20, 60, 120])
    assert y["y_h120"].notna().sum() == len(close) - 120
    assert y["y_h120"].iloc[0] == pytest.approx(math.log(121.0 / 1.0))


# --- split continuity ------------------------------------------------------

def test_split_2018_continuity():
    # 50:1 split on 2018-05-04. yfinance auto_adjust=False closes are split-adjusted (ratio only),
    # so the series is continuous across 2018-04-30 -> 2018-05-04.
    idx = pd.DatetimeIndex(pd.to_datetime(["2018-04-26", "2018-04-27", "2018-04-30", "2018-05-02",
                                           "2018-05-03", "2018-05-04", "2018-05-08"]), name="trade_date")
    raw = pd.DataFrame({"kr_005930_close": [51000.0, 51200.0, 50800.0, 50900.0, 51000.0, 53000.0, 52500.0]},
                       index=idx)
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    feats = make_features(pit, load_features_config())
    r = feats["kr_005930_close__ret"].dropna()
    assert (r.abs() < math.log(50) * 0.5).all()
    assert abs(r.loc["2018-05-04"]) < 0.05


# --- R1: repeated values are not zero returns -----------------------------

def test_us_holiday_repeat_is_nan_not_zero_return():
    # KRX trading days Mon..Fri; US traded Mon, Tue, Thu (Wed = US holiday).
    kr_days = pd.bdate_range("2024-07-01", "2024-07-05")
    raw = pd.DataFrame(index=pd.DatetimeIndex(kr_days, name="trade_date"))
    raw["kr_005930_close"] = [100.0, 101.0, 102.0, 103.0, 104.0]
    raw["us_nvda_close"] = [100.0, 101.0, np.nan, 103.0, np.nan]  # Wed holiday, Fri not yet published
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    # naive diff of the aligned level has a zero on Thu (Wed's session absent -> Tue repeated)
    naive = np.log(pit["us_nvda_close"]).diff()
    assert (naive == 0).any()
    feats = make_features(pit, load_features_config())
    ret = feats["us_nvda_close__ret"]
    mask = feats["us_nvda_close__ret__mask"]
    assert not (ret == 0).any()
    tue, wed, thu, fri = (pd.Timestamp(f"2024-07-0{d}") for d in (2, 3, 4, 5))
    assert np.isnan(ret.loc[tue])  # first observation has no predecessor
    assert ret.loc[wed] == pytest.approx(math.log(101.0 / 100.0))
    assert np.isnan(ret.loc[thu]) and mask.loc[thu] == 1  # repeated Tue value (age 1)
    assert ret.loc[fri] == pytest.approx(math.log(103.0 / 101.0))  # change between distinct observations
    assert (mask[ret.isna()] == 1).all() and (mask[ret.notna()] == 0).all()


def test_nonpositive_price_gives_nan_return():
    raw = _raw_frame(30)
    raw["commodity_wti_close"] = 70.0
    raw.iloc[10, raw.columns.get_loc("commodity_wti_close")] = -5.0
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    feats = make_features(pit, load_features_config())
    ret = feats["commodity_wti_close__ret"]
    assert not np.isinf(ret.dropna()).any()
    assert ret.isna().sum() >= 2


# --- R2: feature set --------------------------------------------------------

def test_feature_matrix_contents():
    raw = _raw_frame(70)
    raw["fx_dxy_close"] = 100.0 + np.arange(70) * 0.1
    raw["us_soxl_close"] = 30.0 + np.arange(70) * 0.1
    raw["index_vix_close"] = 15.0 + np.arange(70) * 0.1
    raw["rate_us_10y_ust"] = 4.0 + np.arange(70) * 0.01
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    feats = make_features(pit, load_features_config())
    cols = set(feats.columns)
    # macro: level and change
    assert {"fx_usd_krw_close", "fx_usd_krw_close__ret", "fx_dxy_close", "fx_dxy_close__ret",
            "index_vix_close", "index_vix_close__ret", "rate_us_10y_ust", "rate_us_10y_ust__diff"} <= cols
    # SOXL: returns only, no level
    assert "us_soxl_close" not in cols and "us_soxl_close__ret" in cols
    # volume: log1p difference
    assert "kr_005930_volume__dvol" in cols
    v = raw["kr_005930_volume"]
    assert feats["kr_005930_volume__dvol"].iloc[5] == pytest.approx(np.log1p(v.iloc[5]) - np.log1p(v.iloc[4]))
    # target asset extras
    for extra in ("kr_005930__log_hl", "kr_005930__log_co", "kr_005930__rv20"):
        assert extra in cols and f"{extra}__mask" in cols
    assert feats["kr_005930__log_hl"].iloc[3] == pytest.approx(math.log(1.02 / 0.98))
    assert feats["kr_005930__log_co"].iloc[3] == pytest.approx(math.log(1 / 0.99))
    # every aligned column keeps mask and age
    for c in ("kr_005930_close", "us_nvda_close", "fx_usd_krw_close", "us_soxl_close"):
        assert f"{c}__mask" in cols and f"{c}__age" in cols


def test_realized_vol_is_causal_20d_std_of_log_return():
    raw = _raw_frame(60)
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    base = make_features(pit, load_features_config())
    t = 40
    expected = base["kr_005930_close__ret"].iloc[t - 19: t + 1].std()
    assert base["kr_005930__rv20"].iloc[t] == pytest.approx(expected)
    assert base["kr_005930__rv20"].iloc[:19].isna().all()
    raw2 = raw.copy()
    raw2.iloc[t + 1:, raw2.columns.get_loc("kr_005930_close")] *= 3.0
    pit2 = align_point_in_time(raw2, load_contract(), max_age=5)
    changed = make_features(pit2, load_features_config())
    assert changed["kr_005930__rv20"].iloc[: t + 1].equals(base["kr_005930__rv20"].iloc[: t + 1])


def test_obs_date_and_datetimes_excluded_by_suffix():
    raw = _raw_frame(40)
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    assert any(c.endswith("__obs_date") for c in pit.columns)
    feats = make_features(pit, load_features_config())
    assert not any(c.endswith(s) for c in feats.columns for s in EXCLUDED_SUFFIXES)
    assert all(pd.api.types.is_numeric_dtype(t) for t in feats.dtypes)
    mixed = pit.join(make_targets(pit["kr_005930_close"], [1]))
    chosen = select_feature_columns(mixed)
    assert not any(c.endswith("__obs_date") for c in chosen)
    assert "y_h1" not in chosen
    assert "kr_005930_close__age" in chosen and "kr_005930_close__mask" in chosen


def test_every_configured_column_has_a_change_kind_rule():
    cfg = load_features_config()
    assert change_kind("rate_us_10y_ust") == "diff"
    assert change_kind("kr_005930_volume") == "logvol"
    assert change_kind("us_amd_close") == "logret"
    assert change_kind("risk_kospi_volatility_20d") is None
    for c in cfg.columns:
        change_kind(c)


# --- R3: frozen feature list ----------------------------------------------

def test_feature_list_frozen():
    cfg = load_features_config()
    assert len(cfg.columns) == len(set(cfg.columns))
    assert sorted(cfg.columns) == sorted(DESIGN_COLUMNS)
    assert set(cfg.columns) | set(cfg.deviation_excluded_columns) == set(load_contract())
    assert not [c for c in cfg.columns if any(x in c for x in
                ("kr_005380", "kr_000270", "kr_012330", "kr_017670", "kr_030200", "kr_032640", "kr_035420",
                 "kr_035720", "us_tsla", "us_gm", "us_tm", "us_vz", "us_t_", "us_googl", "us_meta", "us_amzn"))]
    assert "risk_vix_close" not in cfg.columns
    assert "rate_us_2y" not in cfg.columns and "rate_us_2y_10y_spread" not in cfg.columns
    assert not [c for c in cfg.columns if c.endswith("_fred") or "net_buy" in c]
    assert "us_soxl_close" not in cfg.level_columns
    assert {"us_amd_close", "us_soxx_close", "us_smh_close", "us_soxl_close", "us_spy_close", "us_qqq_close",
            "rate_us_2y_ust", "rate_us_10y_ust", "rate_us_2y_10y_spread_ust"} <= set(cfg.columns)


# --- snapshot --------------------------------------------------------------

def _build(tmp_path, raw, monkeypatch, version="s0_v9", min_obs=1):
    monkeypatch.setattr(ds, "read_wide_table", _fake_reader(raw))
    return ds.build_snapshot(tmp_path / "clean", database_url="postgres://unused", version=version,
                             manifest_dir=tmp_path / "manifests", min_observations=min_obs)


def _no_leftovers(tmp_path):
    clean = tmp_path / "clean"
    assert not list(clean.rglob("*.parquet")) if clean.exists() else True
    assert not [p for p in clean.iterdir()] if clean.exists() else True
    man = tmp_path / "manifests"
    assert not list(man.iterdir()) if man.exists() else True


def test_snapshot_atomic_on_source_failure(tmp_path, monkeypatch):
    def boom(database_url, columns):
        raise SourceUnavailable("db down")
    monkeypatch.setattr(ds, "read_wide_table", boom)
    with pytest.raises(SourceUnavailable):
        ds.build_snapshot(tmp_path / "clean", database_url="x", version="s0_v9",
                          manifest_dir=tmp_path / "manifests")
    _no_leftovers(tmp_path)


def test_snapshot_atomic_on_midbuild_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "read_wide_table", _fake_reader(_raw_frame()))

    def boom(*a, **k):
        raise RuntimeError("write failed")
    monkeypatch.setattr(ds, "_write_parquet", boom)
    with pytest.raises(RuntimeError):
        ds.build_snapshot(tmp_path / "clean", database_url="x", version="s0_v9",
                          manifest_dir=tmp_path / "manifests", min_observations=1)
    _no_leftovers(tmp_path)


def test_snapshot_refuses_to_overwrite_existing_version(tmp_path, monkeypatch):
    _build(tmp_path, _raw_frame(), monkeypatch)
    with pytest.raises(FileExistsError):
        _build(tmp_path, _raw_frame(), monkeypatch)
    assert (tmp_path / "clean" / "s0_v9" / "dataset.parquet").exists()
    assert not [p for p in (tmp_path / "clean").iterdir() if p.name.startswith(".")]


def test_manifest_hash_matches_file(tmp_path, monkeypatch):
    m = _build(tmp_path, _raw_frame(), monkeypatch)
    snap = tmp_path / "clean" / "s0_v9"
    assert m.sha256 == hashlib.sha256((snap / "dataset.parquet").read_bytes()).hexdigest()
    assert m.observations_sha256 == hashlib.sha256((snap / "observations.parquet").read_bytes()).hexdigest()
    on_disk = json.loads((tmp_path / "manifests" / "s0_v9.json").read_text(encoding="utf-8"))
    assert on_disk["sha256"] == m.sha256 and on_disk["observations_sha256"] == m.observations_sha256
    assert on_disk["contract_sha256"] == hashlib.sha256(
        open("configs/data_contract.yaml", "rb").read()).hexdigest()
    assert on_disk["features_cfg_sha256"] == hashlib.sha256(open("configs/features.yaml", "rb").read()).hexdigest()


def test_snapshot_contents_and_manifest_fields(tmp_path, monkeypatch):
    raw = _raw_frame(70)
    m = _build(tmp_path, raw, monkeypatch)
    snap = tmp_path / "clean" / "s0_v9"
    data = pd.read_parquet(snap / "dataset.parquet")
    obs = pd.read_parquet(snap / "observations.parquet")
    assert len(data) == m.rows == 70
    assert m.feature_columns and set(m.feature_columns).isdisjoint(m.target_columns)
    assert m.target_columns == ["y_h1", "y_h5", "y_h20", "y_h60", "y_h120"]
    assert not any(c.endswith("__obs_date") for c in data.columns)
    assert m.dropped_empty_columns == ["rate_kr_3y"]
    assert not any(c.startswith("rate_kr_3y") for c in m.feature_columns)
    assert "us_amd_close" in m.absent_from_source_columns
    assert m.source_columns_nonnull["kr_005930_close"] == 70
    assert m.target_nonnull["y_h1"] == 69 and m.target_nonnull["y_h60"] == 10
    assert m.p_start == "2024-12-19" and "enforced" in m.p_note.lower()
    assert "snapshot" in m.vintage_note.lower()
    assert m.date_min == "2024-03-04"
    # observations: FULL extract, SPEC-§1.2-01 fields
    assert {"event_time", "available_at", "source_id", "vintage", "asset", "column", "value"} <= set(obs.columns)
    n_cells = int(raw[["kr_005930_open", "kr_005930_high", "kr_005930_low", "kr_005930_close",
                       "kr_005930_volume", "us_nvda_close", "fx_usd_krw_close"]].notna().sum().sum())
    assert len(obs) == n_cells == m.observation_rows
    assert (obs["vintage"] == m.vintage).all()
    assert set(obs.loc[obs["column"] == "us_nvda_close", "source_id"]) == {"yfinance:NVDA"}
    assert set(obs.loc[obs["column"] == "us_nvda_close", "asset"]) == {"US_NVDA"}


def test_dataset_values_are_unscaled(tmp_path, monkeypatch):
    raw = _raw_frame(70)
    _build(tmp_path, raw, monkeypatch)
    data = pd.read_parquet(tmp_path / "clean" / "s0_v9" / "dataset.parquet").set_index("trade_date")
    c = raw["kr_005930_close"]
    assert data["kr_005930_close__ret"].iloc[7] == pytest.approx(math.log(c.iloc[7] / c.iloc[6]))
    assert data["y_h5"].iloc[3] == pytest.approx(math.log(c.iloc[8] / c.iloc[3]))
    # levels are raw (no standardization): USD/KRW level stays ~1300
    assert data["fx_usd_krw_close"].dropna().abs().min() > 1000


def test_cli_requires_env_url(monkeypatch, capsys):
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    monkeypatch.setattr(ds, "load_dotenv", lambda *a, **k: False)
    assert ds.main(["--build", "--version", "s0_v9"]) == 2
    assert "SUPABASE_DB_URL" in capsys.readouterr().err


# --- no-trade days (SPEC-§1.2-04) -------------------------------------------

def _halt_frame():
    # 2018-04-27 traded; 04-30..05-03 halted (close repeated, volume 0); 05-04 trades after the split.
    days = pd.DatetimeIndex(pd.to_datetime(["2018-04-26", "2018-04-27", "2018-04-30", "2018-05-02",
                                            "2018-05-03", "2018-05-04", "2018-05-08"]), name="trade_date")
    close = [51000.0, 51200.0, 51200.0, 51200.0, 51200.0, 53000.0, 52500.0]
    raw = pd.DataFrame({
        "kr_005930_open": close, "kr_005930_high": close, "kr_005930_low": close,
        "kr_005930_close": close,
        "kr_005930_volume": [1e6, 1e6, 0.0, 0.0, 0.0, 2e6, 1e6],
    }, index=days)
    return raw


def test_no_trade_rows_masked_and_gap_return_spans_halt():
    raw = _halt_frame()
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    feats = make_features(pit, load_features_config())
    halt = [pd.Timestamp(d) for d in ("2018-04-30", "2018-05-02", "2018-05-03")]
    for col in ("kr_005930_close__ret", "kr_005930_open__ret", "kr_005930_volume__dvol",
                "kr_005930__log_hl", "kr_005930__log_co"):
        assert feats.loc[halt, col].isna().all(), col
        assert (feats.loc[halt, f"{col}__mask"] == 1).all(), col
    assert not (feats["kr_005930_close__ret"].dropna() == 0).any()
    # first traded row after the halt: change against the last traded close (2018-04-27)
    assert feats["kr_005930_close__ret"].loc["2018-05-04"] == pytest.approx(math.log(53000.0 / 51200.0))
    assert feats["kr_005930_volume__dvol"].loc["2018-05-04"] == pytest.approx(math.log1p(2e6) - math.log1p(1e6))


def test_realized_vol_uses_only_real_returns():
    raw = _raw_frame(60)
    raw.iloc[30:33, raw.columns.get_loc("kr_005930_volume")] = 0.0
    raw.iloc[30:33, raw.columns.get_loc("kr_005930_close")] = raw["kr_005930_close"].iloc[29]
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    f = make_features(pit, load_features_config())
    real = f["kr_005930_close__ret"].dropna()
    assert (f["kr_005930_close__ret"].iloc[30:33].isna()).all()
    t = 50
    window = real.loc[:f.index[t]].iloc[-20:]
    assert f["kr_005930__rv20"].iloc[t] == pytest.approx(window.std())


def test_origin_traded_and_targets_use_last_traded_close(tmp_path, monkeypatch):
    raw = _raw_frame(70)
    raw.iloc[20:23, raw.columns.get_loc("kr_005930_volume")] = 0.0
    raw.iloc[20:23, raw.columns.get_loc("kr_005930_close")] = raw["kr_005930_close"].iloc[19]
    m = _build(tmp_path, raw, monkeypatch)
    data = pd.read_parquet(tmp_path / "clean" / "s0_v9" / "dataset.parquet")
    assert data["origin_traded"].dtype == bool
    assert list(data["origin_traded"].iloc[19:24]) == [True, False, False, False, True]
    assert len(data) == 70  # rows kept
    c = raw["kr_005930_close"]
    assert data["y_h1"].iloc[19:23].isna().all()  # t or t+1 is a no-trade row
    assert data["y_h1"].iloc[23] == pytest.approx(math.log(c.iloc[24] / c.iloc[23]))
    assert m.labels_masked_no_trade["y_h1"] == 4  # origins 19, 20, 21, 22
    assert m.labels_masked_no_trade["y_h5"] == 6  # t in 20..22 plus t = 15..17 (t+5 in 20..22)
    assert "origin_traded" not in select_feature_columns(data)


# --- sparse columns ---------------------------------------------------------

def test_sparse_column_rule_drops_and_records(tmp_path, monkeypatch):
    raw = _raw_frame(70)
    raw["fx_cny_krw_close"] = np.nan
    raw.iloc[:3, raw.columns.get_loc("fx_cny_krw_close")] = 190.0
    monkeypatch.setattr(ds, "read_wide_table", _fake_reader(raw))
    m = ds.build_snapshot(tmp_path / "clean", database_url="x", version="s0_v9",
                          manifest_dir=tmp_path / "manifests", min_observations=10)
    assert m.dropped_sparse_columns == ["fx_cny_krw_close"]
    assert "fx_cny_krw_close" not in m.dropped_empty_columns
    assert not any(c.startswith("fx_cny_krw_close") for c in m.feature_columns)
    assert m.min_source_observations == 10
    assert "max_age_default" in m.build_notes and "DATABASE_URL" in m.build_notes["database_url"]
    assert load_features_config().min_source_observations == 250


# --- fix round 2: calendar, labels, duplicates, rv age, truncation -----------

def _cfg1():
    import dataclasses
    return dataclasses.replace(load_features_config(), min_source_observations=1)


def _p(prefix, idx, **cols):
    return pd.DataFrame({f"{prefix}_{k}": v for k, v in cols.items()}, index=pd.DatetimeIndex(idx, name="trade_date"))


def test_make_targets_masked_on_no_trade_exact():
    close = pd.Series([100.0, 110.0, 110.0, 121.0, 133.1])
    traded = pd.Series([True, True, False, True, True])
    y = make_targets(close, [1, 2], traded=traded)
    nan = float("nan")
    assert np.allclose(y["y_h1"].to_numpy(), [math.log(1.1), nan, nan, math.log(1.1), nan], equal_nan=True)
    assert np.allclose(y["y_h2"].to_numpy(), [nan, math.log(121 / 110), nan, nan, nan], equal_nan=True)
    plain = make_targets(close, [1, 2])
    assert plain["y_h1"].iloc[1] == pytest.approx(0.0)  # unmasked default keeps the carry


def test_real_session_no_trade_stays_in_calendar_labels_nan():
    idx = _sessions("2022-02-03", 8)  # includes 2022-02-08 (real KRX session, stale Samsung)
    assert pd.Timestamp("2022-02-08") in idx
    vol = [1e6] * 8
    close = [70000.0, 70500.0, 71000.0, 71000.0, 70800.0, 70900.0, 71500.0, 71600.0]
    vol[idx.get_loc(pd.Timestamp("2022-02-08"))] = 0.0
    close[idx.get_loc(pd.Timestamp("2022-02-08"))] = close[idx.get_loc(pd.Timestamp("2022-02-07"))]
    raw = _p("kr_005930", idx, close=close, volume=vol)
    data, *_ = ds._frames(raw, _cfg1(), vintage="v", horizons=(1, 2), contract_path="configs/data_contract.yaml",
                          p_start=pd.Timestamp("2024-12-19"))
    data = data.set_index("trade_date")
    d8, d7 = pd.Timestamp("2022-02-08"), pd.Timestamp("2022-02-07")
    assert len(data) == 8 and not data.loc[d8, "origin_traded"]
    assert np.isnan(data.loc[d8, "y_h1"]) and np.isnan(data.loc[d7, "y_h1"])
    c = dict(zip(idx, close))
    assert data.loc[pd.Timestamp("2022-02-09"), "y_h1"] == pytest.approx(math.log(c[pd.Timestamp("2022-02-10")] / c[pd.Timestamp("2022-02-09")]))
    assert np.isnan(data.loc[pd.Timestamp("2022-02-04"), "y_h2"])  # t+2 = 02-08 untraded
    assert data.loc[pd.Timestamp("2022-02-03"), "y_h2"] == pytest.approx(math.log(c[d7] / c[pd.Timestamp("2022-02-03")]))


def test_duplicate_rows_are_no_trade_but_differing_volume_is_real():
    idx = _sessions("2006-05-17", 8)
    n = len(idx)
    close = [100.0, 101.0, 101.0, 102.0, 102.0, 103.0, 104.0, 105.0]
    opn = [99.0, 100.0, 100.0, 101.0, 101.0, 102.0, 103.0, 104.0]
    vol = [10.0, 11.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]  # row2 duplicates row1 fully; row4 same OHLC, new volume
    raw = _p("kr_005930", idx, open=opn, high=close, low=opn, close=close, volume=vol)
    raw = raw.join(_p("kr_000660", idx, close=close, volume=vol))
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    from src.tchin.data.features import traded_rows
    t = traded_rows(pit, "kr_005930_close")
    assert list(t) == [True, True, False, True, True, True, True, True]
    t2 = traded_rows(pit, "kr_000660_close")
    assert list(t2) == [True, True, False, True, True, True, True, True]
    f = make_features(pit, load_features_config())
    assert np.isnan(f["kr_005930_close__ret"].iloc[2]) and f["kr_005930_close__ret"].iloc[2 + 1] == pytest.approx(math.log(102 / 101))
    assert f["kr_005930_close__ret"].iloc[4] == 0.0  # real zero: same close, different volume


def test_rv20_masked_and_ages_on_no_trade_rows_then_nan():
    raw = _raw_frame(70)
    cfg = load_features_config()
    k = 40
    raw.iloc[k:k + 8, raw.columns.get_loc("kr_005930_volume")] = 0.0
    raw.iloc[k:k + 8, raw.columns.get_loc("kr_005930_close")] = raw["kr_005930_close"].iloc[k - 1]
    pit = align_point_in_time(raw, load_contract(), max_age=cfg.max_age_default)
    f = make_features(pit, cfg)
    assert f["kr_005930__rv20__age"].iloc[k - 1] == 0 and f["kr_005930__rv20__mask"].iloc[k - 1] == 0
    for j in range(1, cfg.max_age_default + 1):
        assert f["kr_005930__rv20__age"].iloc[k - 1 + j] == j
        assert f["kr_005930__rv20__mask"].iloc[k - 1 + j] == 1
        assert f["kr_005930__rv20"].iloc[k - 1 + j] == pytest.approx(f["kr_005930__rv20"].iloc[k - 1])
    assert np.isnan(f["kr_005930__rv20"].iloc[k + cfg.max_age_default])
    assert f["kr_005930__rv20__mask"].iloc[k + cfg.max_age_default] == 1
    assert f["kr_005930__rv20__mask"].iloc[k + 8] == 0  # traded again


def test_end_to_end_truncation_equals_full_prefix():
    # SPEC-§9-05: features of rows <= c must not depend on data after c.
    raw = _raw_frame(70)
    raw["kr_000660_close"] = 100000.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 70)))
    raw["kr_000660_volume"] = 1e6
    raw.iloc[25:28, raw.columns.get_loc("kr_005930_volume")] = 0.0
    raw.iloc[25:28, raw.columns.get_loc("kr_005930_close")] = raw["kr_005930_close"].iloc[24]
    cfg1 = _cfg1()

    def feats(r):
        data, *_ = ds._frames(r, cfg1, vintage="v", horizons=(1, 5), contract_path="configs/data_contract.yaml",
                              p_start=pd.Timestamp("2024-12-19"))
        return data.set_index("trade_date").drop(columns=["y_h1", "y_h5"])

    full = feats(raw)
    for cut in (raw.index[30], raw.index[45], raw.index[60]):
        part = feats(raw[raw.index <= cut])
        both = full.loc[part.index, part.columns]
        assert both.shape == part.shape
        pd.testing.assert_frame_equal(both.astype(float), part.astype(float), check_exact=False)


def test_empty_sparse_rules_ignore_confirmation_period():
    idx = _sessions("2024-11-20", 60)  # straddles p_start 2024-12-19
    raw = _p("kr_005930", idx, close=np.linspace(100, 110, 60), volume=1e6)
    raw["us_nvda_close"] = np.where(idx >= pd.Timestamp("2024-12-19"), 50.0, np.nan)
    data, obs, empty, sparse, absent, nn, *_ = ds._frames(raw, _cfg1(), vintage="v", horizons=(1,),
                                                     contract_path="configs/data_contract.yaml",
                                                     p_start=pd.Timestamp("2024-12-19"))
    assert "us_nvda_close" in empty  # only has data inside P -> not usable for column selection
    assert not any(c.startswith("us_nvda_close") for c in data.columns)


def test_cli_requires_explicit_version():
    with pytest.raises(SystemExit):
        ds.main(["--build"])


# --- Task 10a: futures roll, excess return, Fear & Greed exclusion ----------

def _ts(*days):
    return [pd.Timestamp(d) for d in days]


def test_roll_dates_wti_rule():
    # REQ: SPEC-§1.1-06, PAPER-§2.1-11 — WTI: 3rd XNYS session before the 25th (4th if the 25th is no session)
    assert list(roll_dates("wti", "2024-01-01", "2024-01-31")) == _ts("2024-01-22")  # 25th = Thu session
    # 2024-02-25 is a Sunday: 4th session before it; 02-19 is Presidents' Day -> 02-20
    assert list(roll_dates("wti", "2024-02-01", "2024-02-29")) == _ts("2024-02-20")
    assert len(roll_dates("wti", "2024-01-01", "2024-12-31")) == 12


def test_roll_dates_other_rules():
    assert list(roll_dates("brent", "2024-01-01", "2024-03-31")) == _ts("2024-01-31", "2024-02-29", "2024-03-28")
    assert list(roll_dates("natural_gas", "2024-01-01", "2024-01-31")) == _ts("2024-01-29")
    assert list(roll_dates("gold", "2024-01-01", "2024-12-31")) == _ts(
        "2024-01-31", "2024-03-28", "2024-05-31", "2024-07-31", "2024-09-30", "2024-11-29")
    assert list(roll_dates("copper", "2024-01-01", "2024-12-31")) == _ts(
        "2024-02-29", "2024-04-30", "2024-06-28", "2024-08-30", "2024-11-29")
    assert list(roll_dates("wti", "2024-01-23", "2024-02-19")) == []  # bounds are inclusive filters
    with pytest.raises(ValueError):
        roll_dates("silver", "2024-01-01", "2024-12-31")


def test_roll_return_masked():
    # REQ: SPEC-§1.1-06, PAPER-§2.1-11 — the roll-day observation's return and the next observation's return
    # are NaN with mask 1; every other return is unchanged.
    raw = _raw_frame(60)  # KRX sessions from 2024-03-04
    raw["commodity_wti_close"] = 70.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.02, 60)))
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    report = {}
    feats = make_features(pit, load_features_config(), report=report)
    ret = feats["commodity_wti_close__ret"]
    mask = feats["commodity_wti_close__ret__mask"]
    plain = observation_change(pit, "commodity_wti_close", "logret")
    obs = pit["commodity_wti_close__obs_date"]
    # WTI rolls inside the sample: 2024-03-20 (25th = Mon), 2024-04-22 (25th = Thu), 2024-05-21 (25th = Sat)
    rolls = roll_dates("wti", obs.min(), obs.max())
    assert list(rolls) == _ts("2024-03-20", "2024-04-22", "2024-05-21")
    distinct = sorted(obs.dropna().unique())
    hit = set()
    for r in rolls:
        if r in distinct:
            hit.add(r)
        later = [d for d in distinct if d > r]
        if later:
            hit.add(later[0])
    hit_rows = obs.isin(hit) & plain.notna()
    assert hit_rows.sum() == 6
    assert ret[hit_rows].isna().all() and (mask[hit_rows] == 1).all()
    pd.testing.assert_series_equal(ret[~hit_rows], plain[~hit_rows], check_names=False)
    assert (mask[~hit_rows] == plain[~hit_rows].isna().astype("int8")).all()
    assert report["roll_masked_returns"]["commodity_wti_close"] == 6
    # the price level of a rolled series is never touched (no level feature for commodities anyway)
    assert "commodity_wti_close" not in feats.columns


def test_roll_masks_only_configured_futures():
    cfg = load_features_config()
    assert cfg.futures_roll == {"commodity_wti_close": "wti", "commodity_brent_close": "brent",
                                "commodity_gold_close": "gold", "commodity_copper_close": "copper",
                                "commodity_natural_gas_close": "natural_gas"}


def test_excess_return_feature():
    # REQ: SPEC-§1.1-04 — Samsung log return minus KOSPI log return on the same KRX day t
    raw = _raw_frame(40)
    raw["index_kospi_close"] = 2600 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.01, 40)))
    raw.iloc[12, raw.columns.get_loc("kr_005930_volume")] = 0.0  # Samsung no-trade day
    raw.iloc[12, raw.columns.get_loc("kr_005930_close")] = raw["kr_005930_close"].iloc[11]
    raw.iloc[20, raw.columns.get_loc("index_kospi_close")] = np.nan  # KOSPI missing
    pit = align_point_in_time(raw, load_contract(), max_age=5)
    f = make_features(pit, load_features_config())
    ex, m = f["kr_005930_excess_kospi"], f["kr_005930_excess_kospi__mask"]
    expect = f["kr_005930_close__ret"] - f["index_kospi_close__ret"]
    pd.testing.assert_series_equal(ex, expect, check_names=False)
    c, k = raw["kr_005930_close"], raw["index_kospi_close"]
    assert ex.iloc[5] == pytest.approx(math.log(c.iloc[5] / c.iloc[4]) - math.log(k.iloc[5] / k.iloc[4]))
    for i in (0, 12, 20):
        assert np.isnan(ex.iloc[i]) and m.iloc[i] == 1
    assert (m == ex.isna().astype("int8")).all()
    assert "kr_005930_excess_kospi" in select_feature_columns(f)


def test_fear_greed_excluded_by_deviation(tmp_path, monkeypatch):
    # REQ: SPEC-§1.1-05, PAPER-§2.1-10 (DEVIATIONS 2026-12-23)
    cfg = load_features_config()
    assert cfg.deviation_excluded_columns == ("sentiment_fear_greed_index",)
    assert "sentiment_fear_greed_index" not in cfg.columns
    assert "sentiment_fear_greed_index" not in cfg.level_columns
    raw = _raw_frame(70)
    raw["sentiment_fear_greed_index"] = 50.0
    raw["commodity_gold_close"] = 2000.0 + np.arange(70.0)
    m = _build(tmp_path, raw, monkeypatch)
    assert m.deviation_excluded_columns == ["sentiment_fear_greed_index"]
    assert not any(c.startswith("sentiment_") for c in m.feature_columns)
    assert set(m.roll_masked_returns) == set(cfg.futures_roll)
    assert m.roll_masked_returns["commodity_gold_close"] >= 1  # 2024-03-28 and 2024-05-31 inside the sample
    assert m.roll_masked_returns["commodity_wti_close"] == 0  # absent column
