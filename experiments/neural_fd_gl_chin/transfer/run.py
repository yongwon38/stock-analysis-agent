"""Saved one-day forecasts only. No training or data store access."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

D = Path(__file__).parent
OLD = D.parent / "diagnosis"
FD = Path("experiments/fd_gl_chin")
rules = (D / "rules.yaml").read_bytes().replace(b"\r\n", b"\n")
digest = hashlib.sha256(rules).hexdigest()
assert digest == "93d9277a30f2a0de44c2b10574bb886dfd8ae31c439405664b5be5ffd0ccf6b4"
R = yaml.safe_load(rules)
T = R["thresholds"]
INFERENCE = R["inference"]
EPS = T["tie_pp"]
SIGNALS = R["signals"]
M = "M6_part"


def save(name, rows):
    pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False, float_format="%.13g")


def read():
    with np.load(OLD / "inputs.npz", allow_pickle=False) as f:
        assert f["dates"].max() == np.datetime64(R["cutoff"])
        a = {
            k: f[k]
            for k in [
                "dates",
                "day",
                "win",
                "sam",
                "symbol",
                "unit",
                "z",
                "raw",
                "R0",
                *SIGNALS[:-1],
            ]
        }
    with np.load(FD / "artifacts/final_2.npz", allow_pickle=False) as f:
        ix = f["at"].argsort()
        assert np.all(np.diff(f["at"][ix]) > 0)
        for model, key in [("R0", "M0"), ("M3", "M3"), ("M4", "M4"), ("M6", "M6"), ("applied", M)]:
            v = f[key + "/A/1"][ix].astype(float)
            if model in a:
                np.testing.assert_array_equal(a[model], v)
            a[model] = v
        ordered = f["at"][ix]
    # final_2's M6_part is already weighted. Recover the unweighted signal
    # directly from the window archives, including windows with zero weight.
    a[M] = np.empty(len(ordered))
    for k in K:
        with np.load(FD / "artifacts" / f"resid_{k:02}.npz") as w:
            mask = a["win"] == k
            np.testing.assert_array_equal(ordered[mask], w["at"])
            a[M][mask] = w["M6/A/1"]
    assert np.array_equal(a["win"], (a["day"] - R["first_test"]) // R["step"])
    assert np.array_equal(a["sam"], a["symbol"] == "005930")
    assert not np.isfinite(a["raw"][a["day"] + 1 >= len(a["dates"])]).any()
    return a


def ratio(e, f):
    v = np.sum(f * f)
    return np.clip(np.sum(e * f) / v, 0, 1) if v > 0 else 0.0


def corr(a, b):
    if len(a) < 2 or not np.ptp(a) or not np.ptp(b):
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def mse(x):
    return np.mean(x * x)


def gain(e, v, y):
    return 100 * (mse(e) - mse(e - v)) / mse(y)


def metrics(y, r, f):
    e = y - r
    g = ratio(e, f)
    overlap = corr(r, f)
    raw = corr(e, f)
    er = corr(e, r)
    denom = (1 - er**2) * (1 - overlap**2)
    return dict(
        n=len(y),
        r0_pp=100 * (1 - mse(e) / mse(y)),
        error_corr=raw,
        overlap=overlap,
        overlap_sq=overlap**2,
        partial=(raw - er * overlap) / np.sqrt(denom) if denom > 0 else np.nan,
        signal_sd=f.std(),
        target_sd=y.std(),
        error_sd=e.std(),
        r0_sd=r.std(),
        direction_pp=200 * np.mean(e * f) / mse(y),
        cost_pp=100 * mse(f) / mse(y),
        full_pp=gain(e, f, y),
        oracle=g,
        oracle_pp=gain(e, g * f, y),
    )


def past(day, win, e, f, eligible):
    gs = []
    for k in range(R["windows"]):
        start = R["first_test"] + k * R["step"]
        old = eligible & (day + 1 < start)
        assert (win[old] < k).all()
        gs.append(ratio(e[old], f[old]))
    return np.array(gs)


def subsets(k):
    return dict(
        all=k >= 0,
        first8=k < 8,
        last9=k >= 8,
        without0=k > 0,
        **{f"w{i:02}": k == i for i in range(R["windows"])},
    )


def classify(v):
    return np.where(v > EPS, "help", np.where(v < -EPS, "harm", "tie"))


def distribution(a, valid):
    rows = []
    for symbol, i in pd.Series(a["symbol"]).groupby(a["symbol"]).indices.items():
        i = i[valid[i]]
        if not len(i):
            continue
        y, r, u, f = a["raw"][i], a["R0"][i], a["unit"][i], a[M][i]
        delta = a["M6"][i] - r
        info = metrics(y, r * u, f * u)
        rows.append(
            dict(
                symbol=symbol,
                **info,
                common_pp=gain(y - r * u, delta * u, y),
                standard_pp=gain(a["z"][i] - r, delta, a["z"][i]),
                applied_sd=(delta * u).std(),
            )
        )
    df = pd.DataFrame(rows)
    df["eligible"] = df.n >= T["min_stock_days"]
    df["outcome"] = classify(df.common_pp)
    save("stocks", df)
    tab = []
    for col in ("common_pp", "standard_pp"):
        pool = df[df.eligible & (df.symbol != "005930")]
        samsung = df.loc[df.symbol == "005930", col].item()
        kind = classify(pool[col])
        for name in ["all", "help", "harm", "tie"]:
            x = pool if name == "all" else pool[kind == name]
            if x.empty:
                continue
            count = (x[col] < samsung - EPS).sum()
            tied = (abs(x[col] - samsung) <= EPS).sum()
            tab.append(
                dict(
                    metric=col,
                    outcome=name,
                    stocks=len(x),
                    share=len(x) / len(pool),
                    samsung_pp=samsung,
                    below=count,
                    tied=tied,
                    percentile=100 * (count + 0.5 * tied) / len(x),
                    **x[
                        [
                            "n",
                            "target_sd",
                            "r0_pp",
                            "signal_sd",
                            "applied_sd",
                            "error_corr",
                            "oracle",
                            "oracle_pp",
                            col,
                        ]
                    ]
                    .median()
                    .to_dict(),
                )
            )
    save("distribution", tab)
    old = pd.read_csv(FD / "by_stock.csv", dtype={"symbol": str}).query("h==1").set_index("symbol")
    shared = df[df.eligible].set_index("symbol")
    assert set(old.index) == set(shared.index)
    np.testing.assert_allclose(
        shared.standard_pp, 100 * (old["M6/A"] - old["M0/A"]).reindex(shared.index), atol=1e-8
    )


def transfer(a):
    valid = np.isfinite(a["raw"]) & np.isfinite(a["unit"]) & np.isfinite(a["z"])
    assert np.array_equal(valid & a["sam"], np.isfinite(a["raw"]) & a["sam"])
    for key in ["R0", "M6", *SIGNALS]:
        assert np.isfinite(a[key][valid]).all()
    s = valid & a["sam"]
    day, win = a["day"], a["win"]
    assert np.all(np.diff(day[s]) > 0)
    y = a["raw"][s]
    r = a["R0"][s] * a["unit"][s]
    e = y - r
    pooled = past(day, win, a["raw"] - a["R0"] * a["unit"], a[M] * a["unit"], valid & ~a["sam"])
    archive = (
        pd.read_csv(FD / "lambda_2.csv")
        .query('way=="A" and h==1')
        .sort_values("window")
        .lambda_g.to_numpy()
    )
    np.testing.assert_allclose(pooled, archive, atol=1e-6)
    np.testing.assert_allclose(a["applied"], archive[win] * a[M], atol=1e-7)
    u = a["unit"][s]
    k = win[s]
    common = (a["M6"][s] - a["R0"][s]) * u
    np.testing.assert_allclose(common, archive[k] * a[M][s] * u, atol=1e-8)
    records = []
    additions = {}
    for name in SIGNALS:
        f = a[name][s] * u
        g = past(day[s], k, e, f, np.ones(len(e), bool))
        v = g[k] * f
        additions[name] = v
        for part, b in subsets(k).items():
            info = metrics(y[b], r[b], f[b])
            hist = gain(e[b], v[b], y[b])
            dates = a["dates"][day[s][b]]
            row = dict(
                signal=name,
                part=part,
                start=dates.min(),
                end=dates.max(),
                **info,
                past_mean_ratio=g[k[b]].mean(),
                past_pp=hist,
                positive_windows=len(np.unique(k[b][g[k[b]] > 0])),
            )
            if name == M:
                row.update(
                    common_mean_ratio=archive[k[b]].mean(),
                    common_pp=gain(e[b], common[b], y[b]),
                    past_minus_common_pp=hist - gain(e[b], common[b], y[b]),
                    common_direction_pp=200 * np.mean(e[b] * common[b]) / mse(y[b]),
                    common_cost_pp=100 * mse(common[b]) / mse(y[b]),
                )
            records.append(row)
    save("signals", records)
    save(
        "weights",
        [
            dict(
                window=j,
                common=archive[j],
                reconstructed=pooled[j],
                past_days=int(np.sum(day[s] + 1 < R["first_test"] + j * R["step"])),
                **{
                    name: next(
                        q["past_mean_ratio"]
                        for q in records
                        if q["signal"] == name and q["part"] == f"w{j:02}"
                    )
                    for name in SIGNALS
                },
            )
            for j in range(R["windows"])
        ],
    )
    distribution(a, valid)
    loss = {m: (e - v) ** 2 for m, v in additions.items()}
    tests = {m: e**2 - error for m, error in loss.items()}
    tests["common"] = e**2 - (e - common) ** 2
    tests["own_vs_common"] = (e - common) ** 2 - loss[M]

    def diff(left, right):
        return (y - a[right][s] * u) ** 2 - (y - a[left][s] * u) ** 2

    tests["GLS"] = diff("M3", "N0-B")
    assert len(tests) == INFERENCE["family"]
    return (
        pd.DataFrame(records),
        tests,
        k,
        y,
        {"N0-B vs M3": -tests["GLS"], "N3-B vs R0": diff("N3-B", "R0")},
    )


def ci(x, block, family, sensitivity=False):
    # Paired circular block draws with a truncated last block, shared across contrasts.
    n = len(x)
    m = (n + block - 1) // block
    rng = np.random.default_rng(R["seed"])
    ext = np.vstack((x, x[:block]))
    p = np.vstack((np.zeros(x.shape[1]), np.cumsum(ext, axis=0)))
    draws = INFERENCE["draws"]
    samples = np.empty((draws, x.shape[1]))
    for i in range(0, draws, 250):
        begin = rng.integers(0, n, size=(250, m))
        end = begin + block
        end[:, -1] = begin[:, -1] + (n - 1) % block + 1
        samples[i : i + 250] = (p[end] - p[begin]).sum(1) / n
    alpha = INFERENCE["alpha"] / 2
    for size in [20000, draws] if sensitivity else [draws]:
        yield (
            size,
            np.quantile(
                samples[:size], [alpha, 1 - alpha, alpha / family, 1 - alpha / family], axis=0
            ).T,
        )


def intervals(group, tests, base, family, sensitivity=False):
    x = 100 * np.column_stack(list(tests.values())) / base
    rows = []
    for block in INFERENCE["blocks"]:
        for draws, bounds in ci(x, block, family, sensitivity):
            for j, (key, (lo, hi, al, ah)) in enumerate(zip(tests, bounds, strict=True)):
                rows.append(
                    dict(
                        group=group,
                        test=key,
                        block=block,
                        draws=draws,
                        family=family,
                        gain_pp=x[:, j].mean(),
                        lo=lo,
                        hi=hi,
                        adjusted_lo=al,
                        adjusted_hi=ah,
                    )
                )
    return pd.DataFrame(rows)


def panel(a):
    ok = (~a["sam"]) & np.isfinite(a["z"])
    day = a["day"][ok]
    y = a["z"][ok]

    def avg(x):
        return pd.Series(x).groupby(day).mean().to_numpy()

    k = (np.unique(day) - R["first_test"]) // R["step"]
    zero = avg(y * y)

    def loss(m):
        return avg((y - a[m][ok]) ** 2)

    delta = loss("linear_M3") - loss("M3")
    sel = pd.read_csv(OLD / "m3_active.csv")
    rows = []
    for j in K:
        on = k == j
        pp = 100 * delta[on].mean() / zero[on].mean()
        rows.append(
            dict(
                window=j,
                products=sel.loc[sel.window == j, "selected"].item(),
                gain_pp=pp,
                outcome=classify(pp).item(),
            )
        )
    save("review_windows", rows)
    return delta, zero, loss("R0") - loss("M6")


K = range(R["windows"])


def review(a, samsung, base):
    delta, z, improvement = panel(a)
    key = "M3 vs linear_M3"
    out = pd.concat(
        [
            intervals("99", {key: delta}, z.mean(), 22, True),
            intervals("Samsung", samsung, base, 22, True),
        ],
        ignore_index=True,
    )
    old = pd.read_csv(OLD / "contrasts.csv")
    for (group, test), d in out.groupby(["group", "test"]):
        left, right = test.split(" vs ")
        row = old[(old.group == group) & (old.model == left) & (old.against == right)].iloc[0]
        np.testing.assert_allclose(d.gain_pp, row.gain * 100, atol=1e-8)
        out.loc[d.index, "original_lo"] = row.family_lo * 100
        out.loc[d.index, "original_hi"] = row.family_hi * 100
        out.loc[d.index, "original_strength"] = row.strength
    save("review_intervals", out)
    return 100 * improvement.mean() / z.mean()


def decisions(records, tests, k, y):
    report = intervals("Samsung", tests, mse(y), INFERENCE["family"])
    save("intervals", report)
    results = {}
    for name, delta in tests.items():
        gains = {
            p: 100 * delta[ix].mean() / mse(y[ix])
            for p, ix in subsets(k).items()
            if p in R["parts"]
        }
        stable = gains["all"] >= T["small_pp"] and min(gains[p] for p in R["parts"][1:]) > EPS
        ci0 = report[report.test == name]
        related = False
        ceiling = np.nan
        if name in SIGNALS:
            frame = records[records.signal == name].set_index("part")
            related = (
                frame.loc["all", "error_corr"] >= T["relation"]
                and (frame.loc[R["parts"][1:], "error_corr"] > 0).all()
            )
            ceiling = frame.loc["all", "oracle_pp"]
            np.testing.assert_allclose(frame.loc["all", "past_pp"], gains["all"], atol=1e-10)
        results[name] = dict(
            test=name,
            **gains,
            related=related,
            oracle_pp=ceiling,
            stable=stable,
            raw_positive=(ci0.lo > 0).all(),
            strong=stable and (ci0.adjusted_lo > T["practical_boundary_pp"]).all(),
        )
    save("criteria", list(results.values()))
    candidates = [
        n for n in SIGNALS if all(results[n][t] for t in ["stable", "related", "raw_positive"])
    ]
    neural = [
        n
        for n in ["N1", "N2", "N3-A", "N3-B", "MLP"]
        if results[n]["related"] and results[n]["oracle_pp"] >= T["small_pp"]
    ]
    decisions = dict(
        customize=results[M]["related"]
        and results[M]["stable"]
        and results["own_vs_common"]["stable"],
        direct_residual=bool(candidates),
        neural_GLS=results["GLS"]["stable"] and results["GLS"]["raw_positive"] and bool(neural),
    )
    save(
        "decisions",
        [
            dict(
                **decisions,
                direct_candidates=" ".join(candidates),
                neural_candidates=" ".join(neural),
            )
        ],
    )


if __name__ == "__main__":
    a = read()
    records, tests, k, y, sam = transfer(a)
    decisions(records, tests, k, y)
    gain99 = review(a, sam, mse(y))
    wins = pd.read_csv(D / "review_windows.csv").outcome.value_counts()
    save(
        "protocol",
        [
            dict(
                seed=R["seed"],
                cutoff=R["cutoff"],
                horizon=1,
                windows=len(K),
                step=R["step"],
                rule_hash=digest,
                **T,
                tests=INFERENCE["family"],
                draws=INFERENCE["draws"],
                blocks=str(INFERENCE["blocks"]),
                confidence=95,
                review_family=22,
                original_draws=5000,
                review_small=20000,
                first=8,
                last=9,
                signal_count=len(SIGNALS),
                samsung_days=len(y),
                panel_pp=gain99,
                panel_count=99,
                wins=wins.help,
                ties=wins.tie,
                losses=wins.harm,
            )
        ],
    )
    print("Verified archived alignment, weights, stock scores and review contrasts.")
