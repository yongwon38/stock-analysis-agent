"""Forecast price of day t + h against the close of that day."""
import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import price_view as pv


@pytest.fixture
def case():
    days = pd.bdate_range("2023-10-02", periods=120)
    close = pd.Series(1000 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 120))), index=days)
    rows = []
    for h in (1, 5):
        for i in range(120 - h):
            y = np.log(close.iloc[i + h] / close.iloc[i])
            for m, loc in (("hist_mean", 0.001), ("oracle", y), ("wrong", -y)):
                rows.append(dict(model=m, horizon=h, date=days[i], y=y, loc=loc, scale=0.02, df=5.0))
    return pd.DataFrame(rows), close


def test_a_forecast_sits_on_its_target_day(case):
    pred, close = case
    actual, models = pv.build(pred, close, ["r"])
    assert actual["dates"][0] == str(close.index[1].date())
    five = models["oracle"]["horizons"]["5"]["median"]
    assert five[:4] == [None] * 4 and five[4:] == actual["close"][4:]
    base = models["hist_mean"]["horizons"]["5"]["median"][4]
    assert base == round(close.iloc[0] * np.exp(0.001))


def test_metrics_of_known_forecasts(case):
    pred, close = case
    _, models = pv.build(pred, close, ["r"])
    good, bad, flat = (models[m]["metrics"]["all"]["1"] for m in ("oracle", "wrong", "hist_mean"))
    assert good["r2"] == 1 and good["up_precision"] == good["down_precision"] == good["inside"] == 1 and good["error"] < 1e-12
    assert bad["up_precision"] == bad["down_precision"] == 0
    assert flat["r2"] == 0 and flat["down_precision"] is None and flat["n_down"] == 0
    assert flat["up_precision"] == pytest.approx(flat["up_rate"])


def test_years_split_by_target_day(case):
    pred, close = case
    _, models = pv.build(pred, close, ["r"])
    m = models["oracle"]["metrics"]
    assert m["2023"]["5"]["n"] == (close.index.year == 2023).sum() - 5
    assert m["2023"]["5"]["n"] + m["2024"]["5"]["n"] == m["all"]["5"]["n"]


def test_locked_days_and_other_price_definitions_are_refused(case):
    pred, close = case
    with pytest.raises(ValueError, match="locked"):
        pv.build(pred, close.iloc[:-1], ["r"])
    with pytest.raises(ValueError, match="price definition"):
        pv.build(pred, close * np.linspace(1, 2, len(close)), ["r"])


def test_a_mean_only_model_has_no_range(case):
    pred, close = case
    pred.loc[pred["model"] == "wrong", ["scale", "df"]] = np.nan
    _, models = pv.build(pred, close, ["r"])
    assert models["wrong"]["metrics"]["all"]["1"]["inside"] is None
    assert set(models["wrong"]["horizons"]["1"]["half"]) == {None}
    pred.loc[pred.index[pred["model"] == "oracle"][0], "scale"] = np.nan
    with pytest.raises(ValueError, match="some forecasts only"):
        pv.build(pred, close, ["r"])
