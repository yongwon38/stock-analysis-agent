"""Paired full-period inference and descriptive breakdowns on bounded one-day archives."""

import numpy as np
import pandas as pd

from .run import OUT, PARENTS, VAR, D, K, R, ex, save

NEW = [m + "_" + v for m in PARENTS for v in VAR]
RAW = [*PARENTS, *NEW]
CAND = NEW + [m + "~" for m in RAW]
ALL = ["R0", "M3", *PARENTS, *CAND]
EPS = R["decision"]["tie_pp"]


def parent(m):
    return m.rstrip("~").split("_")[0]


def contrasts():
    pairs = [("training", m + s, parent(m) + s) for m in NEW for s in ("", "~")]
    pairs += [("width", m + "~", m) for m in RAW]
    pairs += [(ref, m, ref) for ref in ("M3", "R0") for m in CAND]
    assert len(set(pairs)) == 48
    return pairs


def load():
    with np.load(D.parent / "diagnosis/inputs.npz", allow_pickle=False) as f:
        data = {
            key: f[key]
            for key in [
                "dates",
                "day",
                "win",
                "sam",
                "symbol",
                "unit",
                "z",
                "raw",
                *PARENTS,
                "M3",
                "R0",
            ]
        }
    assert data["dates"].max() == np.datetime64(R["cutoff"])
    assert np.array_equal(data["sam"], data["symbol"] == "005930")
    assert not np.isfinite(data["raw"][data["day"] + 1 >= len(data["dates"])]).any()
    for m in NEW:
        data[m] = np.empty(len(data["day"]))
        for k in K:
            ix = data["win"] == k
            with (
                np.load(OUT / f"{m}_{k}.npz") as a,
                np.load(ex.ROOT / f"{parent(m)}_1_{k}.npz") as b,
            ):
                np.testing.assert_array_equal(a["at"], b["at"])
                np.testing.assert_array_equal(data[parent(m)][ix], b["forecast"])
                data[m][ix] = a["forecast"]
        assert np.isfinite(data[m]).all()
    return data


def coefficient(y, f, w):
    den = np.sum(w * f * f)
    return float(np.clip(np.sum(w * y * f) / den, 0, 1)) if den > 0 else 1.0


def calibrate(a):
    rows = []
    day = a["day"]
    for m in RAW:
        a[m + "~"] = np.empty_like(a[m], dtype=float)
    for k in K:
        cur = a["win"] == k
        start = day[cur].min()
        ok = (~a["sam"]) & np.isfinite(a["z"]) & (day + 1 < start)
        assert (a["win"][ok] < k).all()
        d = day[ok]
        w = 1.0 / np.bincount(d)[d]
        for m in RAW:
            alpha = coefficient(a["z"][ok], a[m][ok], w)
            a[m + "~"][cur] = alpha * a[m][cur]
            rows.append(
                dict(
                    model=m,
                    window=k,
                    alpha=alpha,
                    rows=len(d),
                    days=len(np.unique(d)),
                    last_label=a["dates"][d.max() + 1] if len(d) else None,
                    start=a["dates"][start],
                )
            )
    return rows


def resample(loss, block):
    # First column is the past-mean loss. Each draw uses the same dates for all models.
    cfg = R["inference"]
    n = len(loss)
    prefix = np.vstack(
        [np.zeros(loss.shape[1]), np.cumsum(np.vstack([loss, loss[:block]]), axis=0)]
    )
    rng = np.random.default_rng(R["seed"])
    out = []
    for _ in range(cfg["draws"] // 100):
        start = rng.integers(n, size=(100, (n + block - 1) // block))
        end = start + block
        end[:, -1] = start[:, -1] + (n - 1) % block + 1
        sums = (prefix[end] - prefix[start]).sum(1)
        out.append(100 * (1 - sums[:, 1:] / sums[:, :1]))
    return np.vstack(out)


def intervals(group, loss):
    cfg = R["inference"]
    p = cfg["alpha"] / 2
    q = p / cfg["family"]
    rows = []
    scores = 100 * (1 - loss[:, 1:].sum(0) / loss[:, 0].sum())
    for b in cfg["blocks"]:
        sims = resample(loss, b)
        for family, m, ref in contrasts():
            i, j = ALL.index(m), ALL.index(ref)
            lo, hi, adjlo, adjhi = np.quantile(sims[:, i] - sims[:, j], [p, 1 - p, q, 1 - q])
            rows.append(
                dict(
                    group=group,
                    family=family,
                    model=m,
                    ref=ref,
                    block=b,
                    gain=scores[i] - scores[j],
                    lo=lo,
                    hi=hi,
                    adjlo=adjlo,
                    adjhi=adjhi,
                    draws=len(sims),
                    comparisons=cfg["family"],
                    confidence=1 - cfg["alpha"],
                )
            )
    return rows


def evaluate(a, group):
    samsung = group == "Samsung"
    y = a["raw" if samsung else "z"]
    ok = (a["sam"] == samsung) & np.isfinite(y)
    d, k, y, sym = [v[ok] for v in (a["day"], a["win"], y, a["symbol"])]
    assert (d + 1 < len(a["dates"])).all()
    unit = a["unit"][ok] if samsung else 1.0
    f = {m: a[m][ok].astype(float) * unit for m in ALL}
    count = np.bincount(d)
    weights = 1.0 / count[d]

    def daily(x):
        return np.bincount(d, x)[count > 0] / count[count > 0]

    losses = np.column_stack([daily(y * y)] + [daily((y - f[m]) ** 2) for m in ALL])
    scopes = dict(all=k >= 0, first8=k < 8, last9=k >= 8, without0=k > 0)
    scopes.update({f"w{i:02}": k == i for i in K})
    scores, oracle, coverage = [], [], []
    for part, mask in scopes.items():
        idx = np.flatnonzero(mask)
        w = weights[idx] / weights[idx].sum()
        t = y[idx]

        def avg(v, w=w):
            return np.sum(w * v)

        den = avg(t * t)
        centered = t - avg(t)
        spread = np.sqrt(avg(centered**2))
        coverage.append(
            dict(
                group=group,
                part=part,
                rows=len(t),
                days=len(np.unique(d[idx])),
                stocks=len(np.unique(sym[idx])),
                start=a["dates"][d[idx].min()],
                end=a["dates"][d[idx].max()],
                last_label=a["dates"][d[idx].max() + 1],
            )
        )
        rs = {}
        for m in ALL:
            pred = f[m][idx]
            dx = pred - avg(pred)
            sd = np.sqrt(avg(dx**2))
            cov = avg(dx * centered)
            mse = avg((t - pred) ** 2)
            rs[m] = 100 * (1 - mse / den)
            raw = m.rstrip("~")
            base = parent(m) + ("~" if m.endswith("~") else "")
            change = pred - f[base][idx]
            scores.append(
                dict(
                    group=group,
                    part=part,
                    model=m,
                    r2=rs[m],
                    mse=mse,
                    sd=sd,
                    slope=cov / sd**2 if sd else np.nan,
                    corr=cov / (sd * spread) if sd else np.nan,
                    vs_parent=rs[m] - rs[base],
                    vs_raw=rs[m] - rs[raw],
                    vs_M3=rs[m] - rs["M3"] if "M3" in rs else np.nan,
                    vs_R0=rs[m] - rs["R0"],
                    change_rmse=np.sqrt(avg(change**2)),
                    max_abs=np.max(abs(change)),
                    changed_rows=np.count_nonzero(change),
                )
            )
            if part == "all" and m in RAW:
                alpha = coefficient(t, pred, w)
                ceiling = 100 * (1 - avg((t - alpha * pred) ** 2) / den)
                oracle.append(
                    dict(
                        group=group,
                        model=m,
                        alpha=alpha,
                        r2=ceiling,
                        gain=ceiling - rs[m],
                        status="hindsight constant ceiling only",
                    )
                )
        scores[-len(ALL)]["vs_M3"] = rs["R0"] - rs["M3"]
    return scores, oracle, coverage, intervals(group, losses)


def schedule():
    # Patience does not change the validation path before the first stop.
    # Check reconstruction at patience 5 against archived optima and forecasts.
    prior = pd.read_csv(D.parent / "phase1/settings.csv")
    current = pd.read_csv(D / "settings.csv")
    curves = pd.read_csv(D / "curves.csv")
    results = []
    for row in current.itertuples():
        name, k, v = row.parent, row.window, row.variant
        old = prior[(prior.model == name) & (prior.window == k)].iloc[0]
        path = curves[(curves.parent == name) & (curves.window == k) & (curves.variant == v)]
        loss = path.validation_mse.to_numpy()
        assert np.argmin(loss) + 1 == row.best_epoch
        np.testing.assert_allclose(min(loss), row.validation_mse, atol=1e-12, rtol=0)
        same = row.best_epoch == old.best_epoch
        if v == "C":
            best = 0
            for i, x in enumerate(loss):
                if x < loss[best]:
                    best = i
                if i - best >= 5:
                    break
            assert best + 1 == old.best_epoch
            np.testing.assert_allclose(loss[best], old.validation_mse, atol=2e-6, rtol=0)
        results.append(
            dict(
                model=name + "_" + v,
                window=k,
                old_epoch=old.best_epoch,
                epoch=row.best_epoch,
                changed=int(not same),
                epochs_checked=len(loss),
                old_mse=old.validation_mse,
                mse=row.validation_mse,
                delta_mse=row.validation_mse - old.validation_mse,
                old_curve_prefix=min(50, int(old.best_epoch) + 5) if v == "C" else None,
            )
        )
    save("schedule", results)
    save(
        "duration",
        pd.DataFrame(results)
        .groupby("model", as_index=False)
        .agg(
            old_mean=("old_epoch", "mean"),
            new_mean=("epoch", "mean"),
            changed=("changed", "sum"),
            validation_delta=("delta_mse", "mean"),
            checked=("epochs_checked", "mean"),
        ),
    )


def decide(scores, interval):
    s = scores.set_index(["group", "part", "model"])

    def val(m, field, part="all", group="99"):
        return s.loc[(group, part, m), field]

    def strong(m, family):
        rows = interval[
            (interval.group == "99") & (interval.family == family) & (interval.model == m)
        ]
        assert len(rows) == 2
        return bool((rows.adjlo > 0).all())

    rows = []
    for m in NEW:
        full = val(m, "vs_parent")
        last = val(m, "vs_parent", "last9")
        sam = val(m, "vs_parent", group="Samsung")
        passed = full >= 0.05 and last >= 0.02
        close = val(m, "vs_M3") >= -0.05
        diff = val(m, "r2", "last9") - val("N2_" + m[-1], "r2", "last9")
        rows.append(
            dict(
                test="training",
                model=m,
                gain=full,
                first8=val(m, "vs_parent", "first8"),
                last9=last,
                samsung=sam,
                status="성공" if passed else "미달",
                strong=strong(m, "training"),
                samsung_status="안전선 통과" if sam >= -0.1 else "안전선 미달",
                near_M3="근접" if close else "미달",
                vs_matched_N2_last9=diff,
                task3=bool(parent(m) == "N3-B" and passed and close and diff > EPS),
            )
        )
    for m in RAW:
        full, first, last = [val(m + "~", "vs_raw", p) for p in ("all", "first8", "last9")]
        sam = val(m + "~", "vs_raw", group="Samsung")
        passed = full >= 0.015 and min(first, last) > EPS
        rows.append(
            dict(
                test="width",
                model=m,
                gain=full,
                first8=first,
                last9=last,
                samsung=sam,
                status="성공" if passed else "미달",
                strong=strong(m + "~", "width"),
                samsung_status="전달 후보" if sam >= 0.1 else "미달",
            )
        )
    save("decisions", rows)
    summary = []
    for job, subset, threshold in [
        (m, [r for r in rows if r["test"] == "training" and parent(r["model"]) == m], 0.02)
        for m in PARENTS
    ] + [("width", [r for r in rows if r["test"] == "width" and r["model"] in PARENTS], 0.01)]:
        status = (
            "중단"
            if max(r["gain"] for r in subset) < threshold
            else ("후속 검토" if any(r["status"] == "성공" for r in subset) else "보류")
        )
        summary.append(dict(job=job, status=status))
    summary.append(
        dict(job="task3", status="진행 권고" if any(r.get("task3") for r in rows) else "중단")
    )
    save("verdict", summary)


def main():
    a = load()
    schedule()
    save("coefficients", calibrate(a))
    panel, sam = [evaluate(a, g) for g in ("99", "Samsung")]
    combined = [pd.DataFrame(x + y) for x, y in zip(panel, sam, strict=True)]
    scores, oracle, calendar, ci = combined
    old = pd.read_csv(D.parent / "phase1/scores.csv", dtype={"group": str})
    check = scores.merge(old, on=["group", "part", "model"], suffixes=("", "_old"))
    assert len(check) == 32
    np.testing.assert_allclose(check.r2, 100 * check.r2_old, atol=1e-6, rtol=0)
    assert len(ci) == 192
    for row in ci.itertuples():
        part = scores[(scores.group == row.group) & (scores.part == "all")].set_index("model")
        assert abs(row.gain - (part.at[row.model, "r2"] - part.at[row.ref, "r2"])) < 1e-8
    for name, table in zip(["scores", "oracle", "calendar", "intervals"], combined, strict=True):
        save(name, table)
    decide(scores, ci)
    save(
        "comparisons",
        [
            dict(
                group=g,
                part=p,
                family=fam,
                model=m,
                ref=ref,
                gain=table.at[m, "r2"] - table.at[ref, "r2"],
                result="동점"
                if abs(table.at[m, "r2"] - table.at[ref, "r2"]) <= EPS
                else ("승" if table.at[m, "r2"] > table.at[ref, "r2"] else "패"),
            )
            for (g, p), block in scores.groupby(["group", "part"])
            for table in [block.set_index("model")]
            for fam, m, ref in contrasts()
        ],
    )
    print("Checked 32 prior scores and 192 paired intervals.")


if __name__ == "__main__":
    main()
