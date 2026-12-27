"""Daily R0: same inputs as training, refusals, virtual position, one model per page. No database is contacted."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tchin.data.features import _xnys_sessions
from src.tchin.evaluation.portfolio import positions
from src.tchin.serving import predict, r0, registry
from tests.unit.tchin.test_serving import DAYS, raw, runs

CONFIG = Path("configs/serving_r0.yaml")
CFG, MODEL = registry.load_config(CONFIG), registry.load("r0_v1")
SNAPSHOT = Path("data/clean/s0_v4")
SPREAD = [{"horizon": h, "scale": 0.02, "df": 6.0} for h in CFG["horizons"]]


def wide(end="2026-12-18") -> pd.DataFrame:
    """The Samsung columns on Korean days, KOSPI on Korean days, SOX on New York days."""
    r, rng = raw(end), np.random.default_rng(1)
    us = _xnys_sessions()
    us = us[(us >= "2000-01-04") & (us <= end)]

    def walk(n, sd):
        return 1000 * np.exp(np.cumsum(rng.normal(0, sd, n)))

    return r.join(pd.Series(walk(len(r), 0.01), r.index, name=r0.KOSPI), how="outer").join(
        pd.Series(walk(len(us), 0.02), us, name=r0.SOX), how="outer")


def test_model_stops_before_the_locked_period_and_saving_needs_a_switch():
    assert MODEL["fitted_until"] == CFG["fitted_until"] == "2024-12-18"
    assert [int(h) for h in MODEL["horizons"]] == CFG["horizons"] == [1, 5, 20, 60, 120]
    assert all(0 <= m["lambda"] <= 1 for m in MODEL["horizons"].values())
    assert MODEL["parity_with_last_window"] < 1e-6
    assert MODEL["spread_sha256"] == registry.load(MODEL["spread_from"])["sha256"]
    assert isinstance(CFG["save"], bool)


@pytest.mark.skipif(not (SNAPSHOT / "observations.parquet").exists(), reason="local snapshot only")
def test_live_inputs_equal_the_training_inputs():
    from src.tchin.ra.shortcuts import shortcuts

    obs = pd.read_parquet(SNAPSHOT / "observations.parquet")
    obs = obs[obs["column"].isin(r0.columns("005930"))]
    r = obs.pivot(index="event_time", columns="column", values="value").loc[:"2024-12-18"]
    r.index = pd.DatetimeIndex(r.index)
    f = pd.read_parquet(SNAPSHOT / "dataset.parquet").set_index("trade_date").loc[:"2024-12-18"]
    want = shortcuts(f, list(f.columns)).to_numpy(float)
    np.testing.assert_allclose(r0.inputs(r).to_numpy(float), want, rtol=1e-9, atol=1e-12)


def test_later_rows_and_the_same_day_us_session_never_matter():
    a, day = wide(), pd.Timestamp("2026-12-16")
    b = a.copy()
    b.loc[b.index > day] *= 1.2
    b.loc[day, r0.SOX] *= 1.2  # New York closes after the cutoff of the same date
    assert r0.forecast(MODEL, a, day, CFG, SPREAD) == r0.forecast(MODEL, b, day, CFG, SPREAD)
    b.loc["2026-12-15", r0.SOX] *= 1.02
    assert r0.forecast(MODEL, a, day, CFG, SPREAD) != r0.forecast(MODEL, b, day, CFG, SPREAD)


def test_forecast_is_the_mean_plus_the_scaled_inputs():
    a, day = wide(), pd.Timestamp("2026-12-16")
    x = r0.inputs(a.loc[:day]).iloc[-1].to_numpy(float)
    s = {k: np.array(v) for k, v in MODEL["scaler"].items()}
    m = MODEL["horizons"]["5"]
    want = m["hist_mean"] + (np.clip(x, s["lo"], s["hi"]) - s["mean"]) / s["sd"] @ np.array(m["beta"])
    row = r0.forecast(MODEL, a, day, CFG, SPREAD)[1]
    assert row["horizon"] == 5 and row["loc"] == pytest.approx(want, rel=1e-12)
    assert row["price_low"] < row["price_median"] < row["price_high"]


def test_missing_index_values_are_refused():
    a, day = wide(), pd.Timestamp("2026-12-18")
    ok = runs(("2026-12-18T18:30", "2026-12-11", "2026-12-18"))
    r0.check(a, day, DAYS, ok)
    with pytest.raises(predict.Refused, match="지수 자료"):
        r0.check(a, day, DAYS, runs(("2026-12-18T11:00", "2026-12-11", "2026-12-18")))
    for col, when, why in ((r0.KOSPI, "2026-12-18", "코스피"), (r0.KOSPI, "2026-12-01", "코스피"),
                           (r0.SOX, "2026-12-17", "필라델피아")):
        b = a.copy()
        b.loc[when, col] = np.nan
        with pytest.raises(predict.Refused, match=why):
            r0.check(b, day, DAYS, ok)
    b = a.copy()
    b.loc[day, r0.SOX] = np.nan  # that session has not closed yet
    r0.check(b, day, DAYS, ok)


def test_position_starts_in_cash_and_keeps_through_missing_days():
    d = predict.prices(raw(), "005930")
    days = d.index[-6:]
    first = pd.DataFrame({"as_of_date": [days[i].date() for i in (0, 1, 3, 4)], "loc": [0.001, 0.004, -0.001, -0.004]})
    assert predict.position(first.iloc[:1], d, 0.003)["held"] is False
    p = predict.position(first.iloc[:3], d, 0.003)
    assert p["held"] and p["trades"] == 1 and p["last_change"] == str(days[1].date())
    assert not predict.position(first, d, 0.003)["held"]
    assert predict.position(first.iloc[:0], d, 0.003) is None
    assert positions(np.array([np.nan, 0.004, np.nan]), 0.003).tolist() == [0, 1, 1]


def test_band_money_equals_holding_when_always_up_and_cash_when_never():
    d = predict.prices(raw(), "005930")

    def f(loc):
        return pd.DataFrame({"as_of_date": [x.date() for x in d.index[-6:]], "loc": loc})

    m = predict.money(f(0.01), d, 0.003)
    assert m["model"] == pytest.approx(m["hold"]) and m["model_cost"] < m["model"]
    assert predict.money(f(0.0), d, 0.003)["model"] == m["start"]


def test_one_model_failing_never_stops_the_other(monkeypatch):
    import psycopg

    from pipelines import run_daily_forecast as job

    seen, log = [], []
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Conn())
    monkeypatch.setattr(job.store, "log_run", lambda *a: log.append((a[1], a[4])))
    on = {"v": True}
    load = registry.load_config
    monkeypatch.setattr(registry, "load_config", lambda p: load(p) | ({"save": on["v"]} if p == CONFIG else {}))
    def run(url, dry_run, config):
        seen.append(config)
        if config == registry.CONFIG:
            raise RuntimeError
    monkeypatch.setattr(job, "run", run)
    assert job.run_all("") == 1 and seen == list(job.CONFIGS) and log == [("garch_t_v1", "failed")]
    on["v"] = False
    seen.clear()
    job.run_all("")
    assert seen == [registry.CONFIG]
    seen.clear(), log.clear()
    job.run_all("", dry_run=True)
    assert len(seen) == 2 and log == []


def test_the_pages_read_one_version_only():
    assert f'VERSION = "{CFG["version"]}"' in Path("app/api/forecastTables.js").read_text(encoding="utf-8")
    for f in ("forecasts", "record"):
        s = Path(f"app/api/{f}/route.js").read_text(encoding="utf-8")
        assert s.count("symbol = $1") == s.count("version = $2") == 3 and "[SYMBOL]" not in s


def test_the_rule_shown_on_the_page_is_the_rule_of_the_job():
    assert CFG["band"] == 0.003 == registry.load_config(Path("configs/hr_chin_band.yaml"))["round_trip"]
    page = Path("app/record/page.jsx").read_text(encoding="utf-8")
    assert "+0.30%보다 높으면 사고, −0.30%보다 낮으면 팔아요" in page
    words = Path("app/opinion.js").read_text(encoding="utf-8")
    assert '"+0.30% 초과"' in words and '"−0.30% 미만"' in words


def test_the_stocks_shown_for_gl_chin_are_the_listed_members_of_2024():
    t = pd.read_csv("docs/research/s0/gl_chin_stocks.csv", dtype={"symbol": str})
    t = t[(t["last_year"] == 2024) & (t["status"] == "live")]
    shown = json.loads(Path("app/modelStocks.json").read_text(encoding="utf-8"))
    assert {(r["symbol"], r["name"]) for r in shown} == set(zip(t["symbol"], t["name"], strict=True)) and len(shown) == len(t) == 96


def test_the_past_test_of_gl_chin_on_the_page_is_the_saved_one():
    page = Path("app/ModelGuide.jsx").read_text(encoding="utf-8")
    s = pd.read_csv("experiments/gl_chin4/scores.csv").set_index(["model", "h"])["r2"]
    m = pd.read_csv("experiments/gl_chin4/money.csv").set_index("model")["final_krw"]
    for key, value in {"r2": f"−{-100 * s['GSL', 1]:.2f}%", "r0_r2": f"{100 * s['R0', 1]:.2f}%", "money": f"{m['GSL'] / 1e4:,.0f}만원", "r0_money": f"{m['R0'] / 1e4:,.0f}만원"}.items():
        assert f'{key}: "{value}"' in page


def test_trading_log_says_what_changed_and_signals_count_only_beyond_the_band():
    d = predict.prices(raw(), "005930")
    days = d.index[-6:]
    first = pd.DataFrame({"as_of_date": [days[i].date() for i in (0, 1, 3, 4)], "loc": [0.003, 0.004, -0.001, -0.004]})
    log = predict.position(first, d, 0.003)["log"]
    assert [r["action"] for r in log] == ["wait", "sell", "keep", "keep", "buy", "wait"]
    assert log[3]["forecast"] is None and log[4]["forecast"] == pytest.approx(np.expm1(0.004)) and log[0]["day"] == str(days[5].date())
    s = predict.signals(first.assign(realized_return=[0.01, -0.01, 0.0, -0.02]), 0.003)
    assert s == {"n": 4, "up": 1, "up_hits": 0, "down": 1, "down_hits": 1, "actual_up": 1, "actual_down": 2}
    assert predict.signals(first.iloc[:0].assign(realized_return=[]), 0.003)["n"] == 0


def test_round_trips_count_finished_trades_after_cost():
    d = predict.prices(raw(), "005930").copy()
    days = d.index[-8:]
    d.loc[days, "open"] = [1.0, 100, 1, 110, 1, 105, 1, 90]
    d.loc[days, "traded"] = True
    first = pd.DataFrame({"as_of_date": [t.date() for t in days], "loc": [0.004, 0, -0.004, 0, 0.004, 0, -0.004, 0.004]})
    r = predict.round_trips(first, d, 0.003)
    net = 0.9985 ** 2
    assert (r["buys"], r["buy_wins"], r["sells"], r["sell_wins"]) == (2, 1, 1, 1)   # the last purchase has no fill yet
    assert [(x["kind"], x["day"]) for x in r["log"]] == [("buy", str(days[4].date())), ("sell", str(days[2].date())), ("buy", str(days[0].date()))]
    assert np.allclose([x["result"] for x in r["log"]], [90 / 105 * net - 1, 110 / 105 * net - 1, 110 / 100 * net - 1])
    d.loc[days[3], ["open", "traded"]] = [np.nan, False]   # no trade that day: filled at the next traded open
    assert predict.round_trips(first, d, 0.003)["log"][-1]["result"] == pytest.approx(1 / 100 * net - 1)
    assert predict.round_trips(first.iloc[:1], d, 0.003)["buys"] == 0 and predict.round_trips(first.iloc[:0], d, 0.003) is None


def test_the_past_numbers_on_the_page_are_those_of_the_test():
    t = pd.read_csv("experiments/trade_precision/by_model.csv").set_index("model").loc["R0 (RA-TCHIN linear, 22 groups)"]
    line = next(q for q in Path("app/opinion.js").read_text(encoding="utf-8").splitlines() if q.startswith("export const PAST"))
    want = {"buys": t["buys"], "buy": t["buy_win"], "buy_chance": t["buy_win_chance"], "sell": t["sell_win"], "sell_chance": t["sell_win_chance"]}
    for k, x in want.items():
        assert f" {k}: {int(x) if k == 'buys' else round(x, 3)}" in line, k


def test_the_daily_job_needs_no_torch_or_sklearn():
    code = ("import sys, json; import pipelines.run_daily_forecast; "
            "print(json.dumps([m for m in ('torch', 'sklearn') if m in sys.modules]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.splitlines()[-1]) == []


def test_the_label_is_its_overnight_and_daytime_parts():
    from src.tchin.hr.timing import parts, slope

    px = pd.DataFrame({"open": [10.0, 11, 12, 13], "close": [10.5, 11.5, 12.5, 13.5]})
    r = parts(px)
    np.testing.assert_allclose(r["overnight"] + r["daytime"], r["close_to_close"])
    assert r["traded"].iloc[0] == pytest.approx(np.log(12 / 11)) and r["traded"].iloc[-2:].isna().all()
    x = np.random.default_rng(0).normal(size=500)
    assert slope(x, 2 * x + 1)[0] == pytest.approx(2)
