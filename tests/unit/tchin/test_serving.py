"""Daily forecast: frozen model, save conditions, scoring and append-only storage. No database is contacted."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tchin.models.baselines.base import TARGET_RET, prepare_X, slice_block
from src.tchin.models.baselines.econometric import GARCHT
from src.tchin.serving import predict, registry, store

CFG = registry.load_config()
MODEL = registry.load(CFG["version"])
DAYS = predict.sessions()


def raw(end="2024-12-18", seed=0) -> pd.DataFrame:
    """Random prices on real sessions, in the column layout of the wide table."""
    days = DAYS[(DAYS >= "2000-01-04") & (DAYS <= end)]
    rng = np.random.default_rng(seed)
    close = 50_000 * np.exp(np.cumsum(rng.standard_t(6, len(days)) * 0.008))
    f = dict(open=close * 1.001, high=close * 1.01, low=close * 0.99, close=close, volume=rng.uniform(1e6, 2e6, len(days)))
    return pd.DataFrame({f"kr_005930_{k}": v for k, v in f.items()}, index=days)


def kst(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=predict.KST)


def test_forecast_equals_the_baseline_class():
    d = predict.prices(raw(), "005930")
    day = d.index[-1]
    frame = pd.DataFrame({TARGET_RET: d["ret"]})
    train = frame.index[frame.index <= "2015-12-30"]
    X = prepare_X(frame, train, [TARGET_RET], winsorize=False)
    ref = GARCHT(1, 1, horizon=5)
    ref.fit(slice_block(X, 0, len(train)), pd.Series(np.nan, index=train, name="y_h5"))
    mine = registry.fit(d["ret"], d["close"], {5: {"p": 1, "q": 1}}, "2015-12-30")
    row = predict.forecast(mine, d, day, CFG)[0]
    want = ref.predict(X)
    assert row["loc"] == pytest.approx(want.loc[-1], rel=1e-6)
    assert row["scale"] == pytest.approx(want.scale[-1], rel=1e-6)
    assert row["price_low"] < row["price_median"] < row["price_high"]


def test_later_prices_change_neither_the_fit_nor_the_forecast():
    a = raw("2026-12-18")
    b = a.copy()
    b.loc["2024-12-19":] *= 1.07
    da, db = predict.prices(a, "005930"), predict.prices(b, "005930")
    orders = {1: {"p": 1, "q": 1}}
    assert registry.fit(da["ret"], da["close"], orders, "2024-12-18") == registry.fit(db["ret"], db["close"], orders, "2024-12-18")
    day = pd.Timestamp("2024-12-18")
    assert predict.forecast(MODEL, da, day, CFG) == predict.forecast(MODEL, db, day, CFG)


def test_served_model_stops_before_the_locked_period():
    assert MODEL["fitted_until"] == "2024-12-18" == CFG["fitted_until"]
    assert [int(h) for h in MODEL["horizons"]] == CFG["horizons"] == [1, 5, 20, 60, 120]
    changed = json.loads(json.dumps(MODEL))
    changed["ret_mean"] += 1e-9
    assert registry.digest(changed) != MODEL["sha256"]


def test_as_of_day_respects_cutoff_holidays_and_the_next_open():
    f = lambda t: str(predict.as_of_day(kst(t), DAYS).date())
    assert f("2026-12-24T18:30") == "2026-12-24"
    assert f("2026-12-25T12:00") == "2026-12-24"  # Christmas: the market opens again on Monday
    assert f("2026-12-28T08:59") == "2026-12-24"
    for late in ("2026-12-28T09:00", "2026-12-28T17:59"):
        with pytest.raises(predict.Refused):
            f(late)
    assert f("2026-12-28T18:00") == "2026-12-28"


MOVE = CFG["max_daily_move"]


def runs(*rows) -> pd.DataFrame:
    """Collections as (started at KST, first day, last day[, status])."""
    return pd.DataFrame([dict(started_at=kst(r[0]), start_date=r[1], end_date=r[2], status=r[3] if len(r) > 3 else "success")
                         for r in rows], columns=["started_at", "start_date", "end_date", "status"])


def test_missing_untraded_and_impossible_days_are_refused():
    r = raw("2026-12-18")
    day = r.index[-1]
    check = lambda x: predict.check(predict.prices(x, "005930"), day, DAYS, MODEL["fitted_until"], MOVE)
    check(r)
    with pytest.raises(predict.Refused, match="아직 없어요"):
        check(r.iloc[:-1])
    with pytest.raises(predict.Refused, match="비어 있어요"):
        check(r.drop(r.index[-3]))
    for volume, why in ((0, "거래가 없었어요"), (np.nan, "거래량이 아직")):
        x = r.copy()
        x.loc[day, "kr_005930_volume"] = volume
        with pytest.raises(predict.Refused, match=why):
            check(x)
    for since in (1, 6):  # a split on the last day, or prices re-based only inside the collection window
        x = r.copy()
        x.iloc[-since:, :4] /= 5
        with pytest.raises(predict.Refused, match="제한폭"):
            check(x)


def test_a_close_counts_only_when_collected_after_18():
    day = pd.Timestamp("2026-12-18")  # Friday
    ok = lambda *r: predict.confirmed(day, runs(*r))
    evening = ("2026-12-18T18:30", "2026-12-11", "2026-12-18")
    noon = ("2026-12-18T11:00", "2026-12-11", "2026-12-18")
    assert ok(evening) and not ok() and not ok(noon)
    assert not ok((*evening, "failed"))
    assert not ok(("2026-12-19T18:30", "2026-12-19", "2026-12-26"))  # does not cover the day
    assert not ok(noon, evening)  # the noon price may have stayed
    morning = ("2026-12-18T06:23", "2026-12-11", "2026-12-18")
    assert ok(morning, evening) and not ok(morning)  # before the market opens there is no price of the day
    assert ok(noon, evening, ("2026-12-19T18:30", "2026-12-12", "2026-12-19"))


def test_settled_drops_today_before_18():
    d = predict.prices(raw("2026-12-18"), "005930")
    r = runs(("2026-12-17T18:30", "2000-01-01", "2026-12-17"), ("2026-12-18T11:00", "2026-12-11", "2026-12-18"))
    assert str(predict.settled(d, kst("2026-12-18T11:05"), DAYS, r).index[-1].date()) == "2026-12-17"
    assert str(predict.settled(d, kst("2026-12-18T18:40"), DAYS, r).index[-1].date()) == "2026-12-17"


def saved(d: pd.DataFrame, day, h=1, **kw) -> dict:
    base = float(d.loc[day, "close"])
    return dict(id=1, as_of_date=day.date(), horizon=h, base_price=base, loc=0.001, scale=0.01, df=5.0,
                price_low=base * 0.98, price_high=base * 1.02, opinion="neutral") | kw


def test_scoring_waits_for_the_target_day_and_checks_the_base_price():
    d = predict.prices(raw(), "005930")
    last, before = d.index[-1], d.index[-2]
    out, _ = predict.score(pd.DataFrame([saved(d, last), saved(d, before, id=2)]), d, DAYS, MOVE)
    assert [o["forecast_id"] for o in out] == [2]
    assert out[0]["target_date"] == last.date()
    assert out[0]["realized_return"] == pytest.approx(np.log(d["close"].iloc[-1] / d["close"].iloc[-2]))
    out, why = predict.score(pd.DataFrame([saved(d, before, base_price=1.0)]), d, DAYS, MOVE)
    assert out == [] and "기준가" in why[0]


def test_doubtful_outcomes_wait():
    r = raw("2026-12-18")
    d = predict.prices(r, "005930")
    f = pd.DataFrame([saved(d, d.index[-6], h=5)])
    score = lambda x: predict.score(f, predict.prices(x, "005930"), DAYS, MOVE)
    assert score(r)[0][0]["target_date"] == d.index[-1].date()
    out, why = score(r.drop(r.index[-3]))  # a missing session never moves the target
    assert out == [] and "비어" in why[0]
    split, unknown, halted = r.copy(), r.copy(), r.copy()
    split.iloc[-3:, :4] /= 5
    assert score(split)[0] == []
    unknown.loc[unknown.index[-1], "kr_005930_volume"] = np.nan
    assert score(unknown)[0] == []
    halted.loc[halted.index[-1], "kr_005930_volume"] = 0
    assert score(halted)[0][0]["realized_return"] is None


def test_daily_run_keeps_the_first_forecast_and_never_scores_intraday(monkeypatch):
    import psycopg

    from pipelines import run_daily_forecast as job

    table, kept, results, log = {}, {}, {}, []
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: Conn())
    monkeypatch.setattr(job, "read_wide_table", lambda url, cols: table["raw"])
    monkeypatch.setattr(store, "collections", lambda c, s: table["runs"])
    monkeypatch.setattr(store, "register", lambda c, m: None)
    def save(c, v, s, day, rows):
        new = [r for r in rows if (day, r["horizon"]) not in kept]
        kept.update({(day, r["horizon"]): dict(r, id=len(kept) + i, as_of_date=day) for i, r in enumerate(new)})
        return len(new)
    def read(c, v, s):
        cols = ["id", "as_of_date", "horizon", "base_price", "opinion", "price_low", "price_high", "loc", "scale", "df"]
        f = pd.DataFrame(list(kept.values()), columns=cols)
        return f.assign(**{k: [results.get(i, {}).get(k) for i in f["id"]] for k in ("target_date", "realized_return")})
    def add(c, rows):
        results.update({r["forecast_id"]: r for r in rows})
        return len(rows)
    for name, f in (("save", save), ("read", read), ("add_outcomes", add), ("log_run", lambda *a: log.append(a[4:7]))):
        monkeypatch.setattr(store, name, f)

    r = raw("2026-12-18")
    thursday = ("2026-12-17T18:30", "2000-01-01", "2026-12-17")
    table.update(raw=r.iloc[:-1], runs=runs(thursday))
    assert job.run("", now=kst("2026-12-17T18:40")) == "saved" and len(kept) == 5
    first = json.dumps(kept[(r.index[-2].date(), 1)], default=str)
    changed = r.iloc[:-1].copy()
    changed.iloc[-1, :4] *= 1.01
    table["raw"] = changed
    assert job.run("", now=kst("2026-12-17T19:00")) == "exists"
    assert json.dumps(kept[(r.index[-2].date(), 1)], default=str) == first

    table.update(raw=r, runs=runs(thursday, ("2026-12-18T11:00", "2026-12-11", "2026-12-18")))
    assert job.run("", now=kst("2026-12-18T11:05")) == "refused" and results == {}
    table["runs"] = runs(thursday, ("2026-12-18T18:30", "2026-12-11", "2026-12-18"))
    assert job.run("", now=kst("2026-12-18T18:40")) == "saved"
    assert [x["target_date"] for x in results.values()] == [r.index[-1].date()] and log[-1][2] == 1


def test_summary_counts_and_hides_ratios_below_the_minimum():
    d = predict.prices(raw(), "005930")
    n = CFG["min_scored"]
    rows = [saved(d, d.index[-n - 2 + i], id=i, opinion="up" if i % 2 else "down",
                  realized_return=0.01 if i < 15 else -0.01) for i in range(n)]
    done = pd.DataFrame(rows)
    s = predict.summarize(done, MODEL, d, done, CFG)["horizons"]["1"]
    assert (s["n"], s["up_calls"], s["up_hits"], s["down_calls"], s["down_hits"]) == (20, 10, 7, 10, 2)
    assert (s["actual_up"], s["actual_down"]) == (15, 5)
    assert s["in_range"] == 20 and "r2" in s
    few = predict.summarize(done.iloc[1:], MODEL, d, done, CFG)["horizons"]["1"]
    assert few["n"] == 19 and few["in_range"] == 19 and "r2" not in few


def test_money_starts_with_the_first_forecast():
    d = predict.prices(raw(), "005930")
    first = pd.DataFrame([saved(d, day, loc=5.0) for day in d.index[-6:]])  # weight 1 every day = holding
    m = predict.money(first, d)
    assert m["from"] == str(d.index[-6].date()) and m["model"] == pytest.approx(m["hold"])
    assert predict.money(first.iloc[-1:], d) is None


def test_storage_is_append_only_and_closed_to_the_public_address():
    class Conn:
        def __init__(self): self.sql = []
        def execute(self, sql, args=None): self.sql.append(sql)
    c = Conn()
    store.init(c)
    text = "\n".join(c.sql)
    for t in store.LOCKED:
        assert f"before update or delete or truncate on {t} " in text
    for t in store.TABLES:
        assert f"alter table {t} enable row level security" in text
    assert "unique (version, symbol, as_of_date, horizon)" in text
    assert "market_data" not in text and "drop " not in text.lower()
    source = Path("src/tchin/serving/store.py").read_text(encoding="utf-8")
    assert source.count("on conflict do nothing") == 3


def test_constitution_day_is_closed_from_2026_only():
    assert pd.Timestamp("2026-07-17") not in DAYS and pd.Timestamp("2025-07-17") in DAYS
    assert {pd.Timestamp("2026-07-16"), pd.Timestamp("2026-07-20")} <= set(DAYS)
