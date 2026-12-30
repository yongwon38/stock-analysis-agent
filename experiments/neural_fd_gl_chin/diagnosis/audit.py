"""Review tables and numerical cross checks. Only saved outputs, no model estimation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.tchin.evaluation.bootstrap import block_bootstrap_ci
from src.tchin.gl import run_derived as rd
from src.tchin.models.baselines.base import WINSOR_Q_HI, WINSOR_Q_LO
from src.tchin.ra.linear import GRID

from .analyse import moments
from .extract import HASH, NETS, C, D, K, Predictor, R, save


def design():
    g = rd.read(rd.CONFIG)["global"]
    cfg = rd.read("configs/ds_gl_chin.yaml")
    inputs = cfg["inputs"]
    w = rd.read(cfg["base"])["window"]
    market = sum(len(inputs[q]) for q in ("level", "macro", "index")) * len(inputs["move_windows"])
    ridge = g["l1"]
    fractions = g["l2_over_smallest_that_gives_no_pair"]
    rows = []
    for m in R["models"]:
        r0 = m == "R0"
        classic = m in ("M3", "M4", "N0-B", "linear_M3")
        prod = classic and m != "linear_M3"
        n = 15 if r0 else 36 if prod or m in (*NETS, "MLP") else 24
        pars = (
            15
            if r0
            else 25 + 288 * prod
            if classic
            else sum(p.numel() for p in Predictor(m, C).parameters())
        )
        loss = "stock MSE" if r0 else "daily GLS" if m in ("M3", "M4", "linear_M3") else "daily MSE"
        rows.append(
            dict(
                model=m,
                inputs=n,
                stock_products=276 if prod or m in NETS else 0,
                cross_products=12 if prod else 288 if m in NETS else 0,
                total_products=288
                if prod
                else 564
                if m in NETS
                else "implicit"
                if m == "MLP"
                else 0,
                parameters=pars,
                market_extra=market + 1 if m == "M4" else 0,
                calibration_extra=int(m in ("M4", "R0")),
                scaling="stock" if r0 else "pooled + RMS" if classic else "pooled",
                target="return residual/MAD scale" if r0 else "market residual/unit, clipped +/-5",
                loss=loss,
                half_life=0 if r0 else C["half_life"],
                validation_days=w["search"],
                refit_scaler=True,
                selection="ridge or elastic net, past calibration"
                if r0
                else "A"
                if classic
                else "validation daily MSE",
                regularization=str(GRID)
                if r0
                else str(ridge) + (str(fractions) if prod else "")
                if classic
                else "AdamW",
                max_epochs=0 if classic or r0 else C["epochs"],
                patience=0 if classic or r0 else C["patience"],
            )
        )
    save("design", rows)
    m3 = []
    for k in K:
        log = json.loads(
            Path(f"experiments/fd_gl_chin/artifacts/m3_{k:02}.json").read_text(encoding="utf8")
        )["log"]["M3/A/1"]
        m3.append(
            dict(
                window=k,
                ridge=log["ridge"],
                fraction=log["fraction"],
                past_mean=log["past_mean"],
                selected=len(log["pairs"]) if not log["past_mean"] else 0,
            )
        )
    save("m3_active", m3)
    replay = pd.read_csv(D / "replay.csv")
    sel = pd.read_csv(D / "selection.csv")
    rule = R["comparisons"]
    save(
        "protocol",
        [
            dict(
                seed=R["seed"],
                horizon=R["horizon"],
                cutoff=R["cutoff"],
                windows=len(K),
                window=w["step"],
                search=w["search"],
                universe=99,
                checkpoints=len(replay),
                replay_max=replay.max_abs.max(),
                tolerance=R["replay"]["max_abs_error"],
                linear_windows=len(sel),
                linear_parameters=25,
                stock_features=24,
                all_features=36,
                gls_auxiliary_features=40,
                candidate_pairs=288,
                neural_pairs=564,
                rms_normalization=True,
                ablation_cases=4,
                macro_count=9,
                index_count=3,
                beta_count=12,
                gap_count=6,
                scale_reference=1,
                sign_reference=0,
                mse_cov_factor=2,
                n_ridge=len(ridge),
                fractions=len(fractions),
                settings=len(ridge) * len(fractions),
                avg_selected=np.mean([q["selected"] for q in m3]),
                winsor_lo=WINSOR_Q_LO * 100,
                winsor_hi=WINSOR_Q_HI * 100,
                confidence=(1 - rule["alpha"]) * 100,
                family=rule["family"],
                draws=rule["draws"],
                block=rule["block"],
                phase1_family=33,
                rule_hash=HASH,
                market_grid=cfg["ridge"]["alphas"],
                market_variables=market,
                R0_grid=len(GRID),
                R0_MAD=1.4826,
                sd_clip=5,
                halves="8,9",
                without=0,
                beta_days=rd.read("configs/fd_residual.yaml")["parts"]["beta"]["days"],
                unit_days=rd.read(cfg["base"])["targets"]["own"]["vol_days"],
                return_windows="1,5,20,60",
                gap_windows="1,5,20 with/without KOSPI",
                **{
                    k: C[k]
                    for k in (
                        "lr",
                        "epochs",
                        "patience",
                        "weight_decay",
                        "half_life",
                        "batch_size",
                        "rank",
                        "embedding",
                    )
                },
            )
        ],
    )


def verify():
    a = pd.read_csv(D / "summary.csv")
    tests = pd.read_csv(D / "contrasts.csv")
    stocks = pd.read_csv(D / "stocks.csv", dtype={"symbol": str})
    windows = pd.read_csv(D / "windows.csv")
    coverage = []
    for g in R["groups"]:
        all_rows = a[a.group == g]
        table = all_rows.pivot(index="model", columns="part", values="r2")
        w = windows[windows.group == g].pivot(index="part", columns="model", values="r2")
        st = stocks[(stocks.group == g) & (stocks.part == "all")].pivot(
            index="symbol", columns="model", values="r2"
        )
        for record in tests[tests.group == g].itertuples():
            m, b = record.model, record.against
            np.testing.assert_allclose(
                table.loc[m, "all"] - table.loc[b, "all"], record.gain, atol=1e-10
            )
            spread = st[m] - st[b]
            coverage.append(
                dict(
                    group=g,
                    model=m,
                    against=b,
                    stock_positive=(spread > 0).sum(),
                    stock_negative=(spread < 0).sum(),
                    stock_tie=(spread == 0).sum(),
                    window_negative=(w[m] < w[b]).sum(),
                    window_tie=(w[m] == w[b]).sum(),
                    median_stock=spread.median(),
                )
            )
    save("breadth", coverage)
    old = pd.read_csv("experiments/fd_gl_chin/common_and_own.csv")
    for m in ("M3", "M4"):
        prev = old[(old.h == 1) & (old.model == m + "/A")].iloc[0]
        val = a[(a.group == "99") & (a.model == m) & (a.part == "all")].iloc[0]
        np.testing.assert_allclose(
            [prev.common_gain, prev.own_gain], [val.common, val.own], atol=1e-10
        )
    with np.load(D / "inputs.npz") as z:
        idx = (~z["sam"]) & np.isfinite(z["z"])
        y = z["z"][idx]
        days = z["day"][idx]
        diff = (y - z["linear_M3"][idx]) ** 2 - (y - z["M3"][idx]) ** 2
        delta = pd.Series(diff).groupby(days).mean() / pd.Series(y * y).groupby(days).mean().mean()
        for n, prefix in [(1, ""), (22, "family_")]:
            ci = block_bootstrap_ci(delta.to_numpy(), 20, n_boot=5000, alpha=0.05 / n, seed=0)
            np.testing.assert_allclose(
                ci, tests.iloc[0][[prefix + "lo", prefix + "hi"]].to_numpy(float), atol=1e-12
            )
        # Exploratory extension. Express the daily panel baseline in Samsung units.
        s = z["sam"] & np.isfinite(z["raw"])
        unit = z["unit"][s]
        d = z["day"][s]
        win = z["win"][s]
        rows = []
        for model in R["models"]:

            def panel_mean(v):
                return pd.Series(v[idx]).groupby(days).mean().loc[d].to_numpy() * unit

            f = z[model]
            level = pd.Series(f[z["sam"]]).groupby(z["win"][z["sam"]]).mean().to_numpy()[win] * unit
            parts = {"all": win >= 0, "first8": win < 8, "last9": win >= 8, "without0": win > 0}
            parts.update({f"w{i:02}": win == i for i in K})
            for part, t in parts.items():
                x = moments(
                    z["raw"][s][t],
                    (f[s] * unit)[t],
                    np.ones(t.sum()) / t.sum(),
                    level[t],
                    panel_mean(z["z"])[t],
                    panel_mean(f)[t],
                )
                np.testing.assert_allclose(x["common"] + x["own"] + x["cross"], x["r2"], atol=1e-10)
                rows.append(dict(model=model, part=part, **x))
        save("samsung_exploratory", rows)


if __name__ == "__main__":
    torch.manual_seed(R["seed"])
    design()
    verify()
    print("Checks passed")
