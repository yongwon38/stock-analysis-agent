"""Verify networks on bounded one-day data before ablation and a single linear control."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from src.tchin.gl import derived as dv
from src.tchin.gl import fd, own
from src.tchin.gl import run_derived as rd
from src.tchin.gl import run_fd_gl as rg
from src.tchin.gl.run import members
from src.tchin.neural.config import BASE, OUT, read
from src.tchin.neural.dataset import Panel, split
from src.tchin.neural.evaluation import aligned
from src.tchin.neural.model import Predictor
from src.tchin.neural.train import predict
from src.tchin.train.fit_panel import make_store

D = Path(__file__).parent
RULE = D / "rules.yaml"
HASH = "be38bd72f1dc8f8a57764a54eec8289ba367a5a58569e4c0517a77f84ee3c9f9"
assert hashlib.sha256(RULE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == HASH
R = yaml.safe_load(RULE.read_text(encoding="utf8"))
ROOT = OUT / "real" / R["run"]
DEVICE = torch.device("cuda")
C = read()
assert json.loads((ROOT / "config.json").read_text()) == C and C["seed"] == R["seed"] == 0
NETS = R["replay"]["models"]
K = range(R["windows"])


def save(name, rows):
    pd.DataFrame(rows).to_csv(D / f"{name}.csv", index=False)


def load():
    # Use only dated projections, never the generic loader which reads before cutting.
    rule = rd.read(rd.CONFIG)
    given = rd.read(rule["given"])
    base = rd.read(given["base"])
    t = base["targets"]["own"]
    i = given["inputs"]
    cutoff = pd.Timestamp(R["cutoff"])
    assert cutoff == pd.Timestamp("2024-12-18")
    filt = [("trade_date", "<=", cutoff)]
    mapping = {**i["macro"], **i["index"]}
    market = pd.read_parquet(
        "data/clean/s0_v4/dataset.parquet",
        filters=filt,
        columns=[
            "trade_date",
            *mapping.values(),
            "fx_usd_krw_close",
            "index_vix_close",
            *dv.YIELDS.values(),
        ],
    ).reset_index(drop=True)
    dates = pd.DatetimeIndex(market.trade_date)
    assert dates.is_monotonic_increasing and dates.is_unique and dates.max() == cutoff
    path = Path("data/clean/panel_v2_full")
    fields = [
        "kr_005930" + x
        for x in ("_close__ret", "__log_co", "_high__ret", "_low__ret", "_volume__dvol")
    ]
    raw = pd.read_parquet(
        path / "own.parquet", columns=["symbol", "trade_date", "y_h1", *fields], filters=filt
    )
    assert raw.trade_date.max() <= cutoff
    raw.loc[raw.trade_date == cutoff, "y_h1"] = np.nan
    ranks = pd.read_parquet(path / "ranks.parquet", filters=[("year", "<=", cutoff.year)])
    man = json.loads(Path("data/manifests/panel_v2_full_train.json").read_text(encoding="utf8"))
    s = make_store(raw, ranks, man["assets"], man["n_sectors"], fields, dates, [1])
    ret = s.own[fields[0]].to_numpy(float)
    wide = np.full((len(dates), len(s.symbols)), np.nan)
    wide[s.day, s.stock] = ret
    sd = pd.DataFrame(wide).rolling(t["vol_days"], min_periods=40).std().to_numpy()[s.day, s.stock]
    sd = np.maximum(sd, t["vol_floor"])
    d = SimpleNamespace(dates=dates, store=s)
    member = members(d, base)
    sam = (s.stock == s.target) & (
        np.arange(len(s.day)) - s.start[s.stock] >= base["inputs"]["lookback"] - 1
    )
    assert not (sam & member).any()
    row = np.flatnonzero(np.isin(s.stock, np.union1d(np.unique(s.stock[member]), [s.target])))
    u = rd.Setup.__new__(rd.Setup)
    u.rule, u.c, u.base, u.hs, u.d = rule, given, base, [1], d
    u.day, u.stock, u.member, u.samsung = s.day[row], s.stock[row], member[row], sam[row]
    u.chip = np.zeros(len(row), bool)  # sector and local corrections unused
    u.time = rd.day_weights(len(dates), {"half_life": rule["global"]["half_life"]})
    start = np.r_[0, np.flatnonzero(np.diff(u.stock)) + 1, len(row)]
    change = pd.DataFrame({k: market[v].to_numpy(float) for k, v in mapping.items()})
    for k, v in dv.YIELDS.items():
        change[k] = dv.yield_changes(change[k].to_numpy(), market[v].to_numpy(float))
    level = pd.DataFrame(
        {
            "vix": market.index_vix_close,
            "usd_krw": market.fx_usd_krw_close,
            **{k: market[v] for k, v in dv.YIELDS.items()},
        }
    )
    u.parts, x = dv.variables(
        s.own.iloc[row].reset_index(drop=True),
        sd[row],
        start,
        u.day,
        change,
        level,
        [1],
        rule["inputs"]["days"],
    )
    u.names = list(x[1])
    u.x = {1: np.column_stack(list(x[1].values())).astype(np.float32)}
    f4 = u.columns("F4")
    cols = [
        j
        for j in f4
        if not u.names[j].startswith("shock_")
        and u.names[j] not in ["vix_level", *u.parts["regime"]]
    ]
    cols.extend(u.names.index("shock_" + q) for q in rg.dg.SHOCKS)
    assert len(cols) == 36
    u.cols = cols
    y = s.y[row]
    mean = own.past_mean(s.y, s.start, [1])[row]
    kret = change.kospi.to_numpy()
    ym, mm, _ = rg.kospi_parts(kret, [1], t["vol_days"], t["vol_floor"])
    beta = rg.past_beta(
        ret, kret[s.day], s.start, rd.read("configs/fd_residual.yaml")["parts"]["beta"]
    )[row]
    u.unit = sd[row]
    u.raw = (y - mean)[:, 0]
    u.z = np.clip(u.raw / u.unit, -5, 5)
    u.zu = np.clip(fd.split(y, mean, beta, ym[u.day], mm[u.day])[:, 0] / u.unit, -5, 5)
    u.at = np.flatnonzero((u.member | u.samsung) & (u.day >= rd.bounds(u, 0)[0]))
    u.win = (u.day[u.at] - rd.bounds(u, 0)[0]) // 250
    u.symbol = np.array(s.symbols)[u.stock[u.at]]
    save(
        "variables",
        [
            dict(index=j, name=u.names[c], kind="stock" if j < 24 else "shock")
            for j, c in enumerate(cols)
        ],
    )
    return u


def forecast(u):
    result = {}
    with np.load(BASE) as a:
        for name in ("M0", "M3", "M4"):
            result["R0" if name == "M0" else name] = aligned(a["at"], a[name + "/A/1"], u.at)
    for name in ("N0-B", "N1", "N2", "N3-A", "N3-B", "MLP"):
        out = np.empty(len(u.at))
        for k in K:
            with np.load(ROOT / f"{name}_1_{k}.npz") as a:
                assert np.array_equal(a["at"], u.at[u.win == k])
                out[u.win == k] = a["forecast"]
        result[name] = out
    return result


def panel(u, k):
    a, b = rd.bounds(u, k)
    parts = split(u, a, b, 1, u.zu)
    assert u.day[parts["fit"]].max() + 1 < a - 250 and u.day[parts["refit"]].max() + 1 < a
    near = np.flatnonzero(u.day < b)
    data = Panel(u.x[1][np.ix_(near, u.cols)], u.zu[near], u.stock[near], u.day[near], DEVICE)
    data.scale(np.searchsorted(near, parts["refit"]))
    assert np.array_equal(parts["test"], u.at[u.win == k])
    return data, np.searchsorted(near, parts["test"])


@torch.no_grad()
def replay(u, f):
    checks = []
    for remove in [False, True]:
        for k in K:
            p, ix = panel(u, k)
            for name in NETS:
                net = Predictor(name, C).to(DEVICE).eval()
                state = torch.load(
                    ROOT / f"{name}_1_{k}.pt", map_location=DEVICE, weights_only=True
                )
                assert state["phase"] == "refit" and state["epoch"] == state["best_epoch"]
                net.load_state_dict(state["net"])
                if not remove:
                    y = predict(net, p, ix, C).cpu().numpy()
                    err = np.abs(y - f[name][u.win == k])
                    checks.append(
                        dict(
                            model=name,
                            window=k,
                            n=len(ix),
                            epoch=state["epoch"],
                            max_abs=err.max(),
                            mae=err.mean(),
                        )
                    )
                    continue
                w = net.head.weight.clone()
                for variant in R["replay"]["variants"]:
                    net.head.weight.copy_(w)
                    if variant in ("main", "main_cross"):
                        net.head.weight[:, : C["rank"]] = 0
                    if variant in ("main", "main_stock"):
                        net.head.weight[:, C["rank"] :] = 0
                    if variant == "products":
                        net.main.weight.zero_()
                        net.main.bias.zero_()
                    key = name + "." + variant
                    if key not in f:
                        f[key] = np.empty(len(u.at))
                    f[key][u.win == k] = predict(net, p, ix, C).cpu().numpy()
            print("remove" if remove else "reproduce", k, flush=True)
        if not remove:
            save("replay", checks)
            assert all(q["max_abs"] <= R["replay"]["max_abs_error"] for q in checks)
    for name in NETS:
        # Original main + head addition is rounded to BF16 on the GPU.
        combined = (
            torch.tensor(f[name + ".main"] + f[name + ".products"]).bfloat16().float().numpy()
        )
        np.testing.assert_array_equal(combined, f[name])


def linear(u, f):
    assert u.rule["global"]["l1"] == R["linear_M3"]["ridge"]
    assert u.rule["global"]["half_life"] == 1250 and u.base["window"]["search"] == 250
    layout = SimpleNamespace(
        cols=u.cols[:24],
        pairs=torch.empty((2, 0), dtype=torch.long, device=DEVICE),
        n_main=24,
        sets={"linear": torch.arange(24, device=DEVICE)},
        names=[u.names[j] for j in u.cols[:24]],
    )
    out = np.empty(len(u.at))
    choices = []
    for k in K:
        path = D / f"linear_{k:02}.npz"
        if not path.exists():
            problem = rd.Problem(u, k, 1, u.zu, DEVICE)
            assert np.array_equal(problem.row[rg.dg.test_rows(problem)], u.at[u.win == k])
            model = rg.Fitted(problem, layout)
            model.fr = [1.0]  # No pairs; one solution per ridge.
            q = model.search("linear")
            pred, info = model.forecast("linear", q["best"], q["zero"])
            np.savez_compressed(
                path,
                at=u.at[u.win == k],
                forecast=pred,
                ridge=info["ridge"],
                past_mean=q["zero"],
                validation=q["curve"].mean(0),
                rules=HASH,
            )
        with np.load(path) as a:
            assert str(a["rules"]) == HASH and np.array_equal(a["at"], u.at[u.win == k])
            out[u.win == k] = a["forecast"]
            choices.append(
                dict(
                    window=k,
                    ridge=a["ridge"].item(),
                    past_mean=a["past_mean"].item(),
                    **dict(
                        zip(
                            ["mean"] + ["ridge_" + str(v) for v in R["linear_M3"]["ridge"]],
                            a["validation"],
                            strict=True,
                        )
                    ),
                )
            )
    save("selection", choices)
    f["linear_M3"] = out


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_bf16_supported()
    u = load()
    f = forecast(u)
    replay(u, f)
    linear(u, f)
    at = u.at
    np.savez_compressed(
        D / "inputs.npz",
        day=u.day[at],
        win=u.win,
        symbol=u.symbol.astype(str),
        dates=u.d.dates.to_numpy(),
        sam=u.samsung[at],
        unit=u.unit[at],
        raw=u.raw[at],
        z=u.z[at],
        **f,
    )
    print("completed", len(at))


if __name__ == "__main__":
    main()
