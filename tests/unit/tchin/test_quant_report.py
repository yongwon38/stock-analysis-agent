"""Performance page data (design §8.9).

# REQ: SPEC-§8.1-04, SPEC-§8.1-12, PAPER-§7.2-06
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.tchin.evaluation import portfolio as pf
from src.tchin.evaluation import quant_report as qr


def prices(start="2019-06-03", n=700, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.004, n))
    return pd.DataFrame({"open": o, "close": c}, days)


def forecasts(px, h=1, seed=1):
    rng = np.random.default_rng(seed)
    days = px.index[5:-5]
    base = pd.DataFrame({"horizon": h, "date": days, "y": rng.normal(0, 0.02, len(days)), "scale": 0.02, "df": 5.0})
    return pd.concat([base.assign(model="hist_mean", loc=0.001),
                      base.assign(model="noise", loc=rng.normal(0, 0.01, len(days)))], ignore_index=True)


def test_sparse_chart_keeps_the_deepest_daily_loss():
    e = np.array([1.0, 1.1, 0.55, 1.1, 1.2, 1.2])
    assert qr.worst_drawdowns(e, np.array([0, 3, 5])) == [0, -500, 0]


def test_page_figures_agree_with_each_other():
    px = prices()
    table = qr.single_stock(forecasts(px), px, px["close"])
    whole = table[0]
    assert whole["id"] == "all" and [p["id"] for p in table[1:]] == ["2022", "2021", "2020"][-len(table[1:]):]
    for r in whole["rows"]:
        key = f"{r['model']}|{r['horizon']}|{r['rule']}"
        assert whole["curves"][key][-1] * 1e4 == pytest.approx(r["final_krw"], abs=5000)
        assert min(whole["drawdowns"][key]) / 1000 == pytest.approx(r["max_drawdown"], abs=6e-4)
        grown = np.prod(1 + np.array(whole["monthly"][key]) / 1000)
        assert grown == pytest.approx(r["total_return"] + 1, rel=0.02)
        assert len(whole["monthly"][key]) == len(whole["dates"]) - 1
    always = next(r for r in whole["rows"] if (r["model"], r["rule"]) == ("hist_mean", "switch"))
    assert always["final_krw"] == pytest.approx(whole["benchmark"][0]["final_krw"]) and always["verdict"] == "same"


def test_single_years_carry_no_verdict():
    px = prices()
    for p in qr.single_stock(forecasts(px), px, px["close"])[1:]:
        assert "monthly" not in p
        assert all(r["verdict"] is None and r["alpha_t"] is None and r["luck_adjusted"] is None for r in p["rows"])


def test_later_prices_do_not_change_an_earlier_year():
    px = prices()
    changed = px.copy()
    changed.loc["2021":] *= np.linspace(1, 3, len(changed.loc["2021":]))[:, None]
    pred = forecasts(px)
    a, b = (next(p for p in qr.single_stock(pred, x, px["close"]) if p["id"] == "2020") for x in (px, changed))
    assert a["curves"] == b["curves"]


def test_locked_period_and_mixed_snapshots_are_refused(tmp_path):
    px = prices()
    for name, sha in (("a", "x"), ("b", "y")):
        d = tmp_path / name
        d.mkdir()
        forecasts(px).to_parquet(d / "predictions.parquet")
        (d / "manifest.json").write_text(json.dumps({"snapshot_sha256": sha, "p_start": "2020-06-01"}), encoding="utf-8")
    with pytest.raises(ValueError, match="locked"):
        qr._load([tmp_path / "a"], "predictions.parquet")
    with pytest.raises(ValueError, match="not comparable"):
        qr._load([tmp_path / "a", tmp_path / "b"], "predictions.parquet")


def test_costs_only_lower_the_result():
    px = prices()
    for r in qr.single_stock(forecasts(px), px, px["close"])[0]["rows"]:
        money = [c["final_krw"] for c in r["costs"]]
        assert len(money) == len(pf.COSTS) and money == sorted(money, reverse=True)


def test_page_is_split_by_view(tmp_path):
    qr.write_page({"runs": ["r"], "views": {"samsung": [{"id": "all"}], "n20": [{"id": "2024"}]}}, tmp_path / "p.json")
    first = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert first["view_ids"] == ["samsung", "n20"] and list(first["views"]) == ["samsung"]
    assert json.loads((tmp_path / "views" / "n20.json").read_text(encoding="utf-8")) == {"periods": [{"id": "2024"}]}
