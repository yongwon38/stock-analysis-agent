"""Figures of the diagnosis from its csv files.  python -m experiments.gl_chin_diagnosis.figures"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.gl_chin_diagnosis.diagnose import OUT

BLUE, ORANGE, AQUA, INK, GREY, LINE = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": LINE, "axes.axisbelow": True, "figure.dpi": 110})
NAME = {"static": "정적 GL-CHIN", "temporal": "인코더 GL-CHIN", "linear": "곱 없음", "only_stock_columns": "시장 공통 변수 16개 제외", "F3": "국면 변수 3개 제외", "no_usd_krw_position": "환율 위치만 제외", "no_market_pairs": "시장×시장 곱 제외",
        "pairs12": "민감도×충격 12쌍만", "mse": "단순 제곱오차", "no_decay": "시간 감쇠 없음", "ewma": "현재값 대신 평균", "static_plus_ewma": "현재값 + 평균", "static_plus_splines": "현재값 + 과거 6개", "r0_columns": "R0의 입력 15개", "wide_ridge": "더 강한 벌점 허용"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def variants() -> None:
    t = pd.read_csv(OUT / "comparisons.csv")
    order = ["temporal", "linear", "pairs12", "no_market_pairs", "only_stock_columns", "F3", "no_usd_krw_position", "ewma", "static_plus_ewma", "static_plus_splines", "mse", "no_decay", "wide_ridge", "r0_columns"][::-1]
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    for a, h in zip(ax, (1, 5, 20), strict=True):
        q = t[(t["against"] == "static") & (t["h"] == h)].set_index("variant").loc[order]
        y = np.arange(len(order))
        a.hlines(y, 100 * q["99_lo"], 100 * q["99_hi"], color=BLUE, lw=2)
        a.plot(100 * q["99_gain"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        a.axvline(0, color=GREY, lw=1)
        a.set_yticks(y, [NAME[n] for n in order]), a.set_title(f"{h}일 뒤", loc="left"), a.set_xlabel("정적 GL-CHIN보다 줄어든 오차 (%)")
    fig.suptitle("한 가지씩 바꿨을 때 99종목의 오차 (점: 평균, 선: 95% 구간, 오른쪽이 개선)", x=0.01, ha="left")
    save(fig, "variants")


def windows() -> None:
    b = pd.read_csv(OUT / "by_window.csv")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for a, c, n in zip(ax, ("stocks_r2", "samsung_r2"), ("99종목", "삼성전자"), strict=True):
        for m, col, d in (("static", BLUE, -0.2), ("r0_own", ORANGE, 0.2)):
            q = b[(b["h"] == 20) & (b["variant"] == m)]
            a.bar(q["window"] + d, 100 * q[c], 0.36, color=col, label={"static": "정적 GL-CHIN", "r0_own": "R0 (선형, CHIN 아님)"}[m])
        a.axhline(0, color=GREY, lw=1), a.set_ylabel("20일 R² (%)"), a.set_title(n, loc="left"), a.grid(axis="x", visible=False)
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].set_xticks(range(17), [f"{2007 + k}~" for k in range(17)], fontsize=8), ax[1].set_xlabel("평가 구간 (각 250거래일, 시작 연도는 대략)")
    fig.suptitle("20일 예측의 손실은 첫 구간(2007-10~2008-10)에 몰려 있다", x=0.01, ha="left")
    save(fig, "loss_by_window")


def pieces() -> None:
    p = pd.read_csv(OUT / "pieces.csv")
    n = {"intercept": "절편", "main_s": "종목별 변수", "main_m": "시장 공통 변수", "pair_ss": "종목×종목", "pair_sm": "종목×시장", "pair_mm": "시장×시장"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, h in zip(ax, (1, 5, 20), strict=True):
        q = p[(p["variant"] == "static") & (p["h"] == h) & (p["on"] == "99 stocks")].set_index("piece").loc[list(n)[::-1]]
        y = np.arange(6)
        a.hlines(y, 100 * q["lo"], 100 * q["hi"], color=BLUE, lw=2), a.plot(100 * q["gain_of_having_it"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        a.axvline(0, color=GREY, lw=1), a.set_yticks(y, list(n.values())[::-1]), a.set_title(f"{h}일 뒤", loc="left"), a.set_xlabel("그 성분이 있어서 줄어든 오차 (%)")
    fig.suptitle("예측을 이루는 성분의 기여 (정적 GL-CHIN, 99종목. 왼쪽이면 있어서 손해)", x=0.01, ha="left")
    save(fig, "pieces")


def penalty() -> None:

    from experiments.gl_chin_diagnosis.diagnose import ART
    c = pd.concat([pd.read_parquet(ART / f"curves_{k:02d}.parquet") for k in range(17)])
    c = c[(c["variant"] == "static") & (c["candidate"] >= 0)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, h in zip(ax, (1, 5, 20), strict=True):
        q = c[c["h"] == h].copy()
        g = q.groupby("window")
        x, y = q["search"] / g["search"].transform("mean") - 1, q["test"] / g["test"].transform("mean") - 1
        a.scatter(100 * x, 100 * y, s=9, color=BLUE, alpha=0.35, lw=0)
        k = q["chosen"]
        a.scatter(100 * x[k], 100 * y[k], s=48, color=ORANGE, edgecolor="white", lw=1, label="실제로 고른 것")
        lim = np.nanquantile(np.abs(np.r_[100 * x, 100 * y]), 0.985)
        a.set_xlim(-lim, lim), a.set_ylim(-lim, lim), a.axhline(0, color=GREY, lw=0.8), a.axvline(0, color=GREY, lw=0.8)
        a.set_title(f"{h}일 뒤", loc="left"), a.set_xlabel("선택용 1년의 오차 (구간 평균 대비 %)")
    ax[0].set_ylabel("다음 1년의 오차 (구간 평균 대비 %)"), ax[0].legend(frameon=False, loc="lower left")
    fig.suptitle("벌점 48개 후보: 1년 자료에서 좋았던 후보가 다음 해에도 좋은가 (가로와 세로의 관계가 거의 없다)", x=0.01, ha="left")
    save(fig, "penalty_choice")


def drift() -> None:
    d = pd.read_csv(OUT / "column_drift.csv")
    d = d[d["h"] == 20]
    order = d.assign(m=d["mean"].abs()).groupby("name")["m"].mean().sort_values(ascending=False).index[:12]
    m = d.pivot(index="name", columns="window", values="mean").loc[order]
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#efefef", "#f5a4a4", "#b52a2b"])
    fig, a = plt.subplots(figsize=(11, 4.6))
    im = a.imshow(m, cmap=cm, vmin=-3, vmax=3, aspect="auto")
    a.set_yticks(range(len(m)), m.index), a.set_xticks(range(17), range(17)), a.grid(False), a.set_xlabel("평가 구간")
    for i in range(len(m)):
        for j in range(17):
            v = m.iloc[i, j]
            if abs(v) >= 1:
                a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 1.8 else INK)
    fig.colorbar(im, label="평가 기간의 평균 (학습 기간의 표준편차 단위)")
    fig.suptitle("학습 때와 가장 많이 달라진 입력 변수 12개", x=0.01, ha="left")
    save(fig, "column_drift")


def lags() -> None:
    w = pd.read_csv(OUT / "encoder_lag_weights.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    k = [f"k{i}" for i in range(60)]
    for a, h in zip(ax, (1, 5, 20), strict=True):
        q = w[w["h"] == h]
        v = q[k].abs().div(q[k].abs().sum(1), axis=0).cumsum(axis=1)
        lo, mid, hi = v.quantile([0.1, 0.5, 0.9]).to_numpy()
        a.fill_between(range(60), 100 * lo, 100 * hi, color=BLUE, alpha=0.18, lw=0), a.plot(range(60), 100 * mid, color=BLUE, lw=2, label="학습된 인코더 (가운데값, 띠는 10~90%)")
        a.axhline(100, color=ORANGE, lw=2, label="정적 모델 (전부 오늘 값)")
        a.set_title(f"{h}일 뒤 (움직인 변수 {len(q)}개, 17개 구간 합)", loc="left"), a.set_xlabel("며칠 전까지"), a.set_ylim(0, 104)
    ax[0].set_ylabel("누적 비중 (%)"), ax[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("인코더가 과거 60일에 준 비중 (움직인 변수만)", x=0.01, ha="left")
    save(fig, "encoder_lags")


def planted() -> None:
    p = pd.read_csv(OUT / "planted_summary.csv")
    p = p[(p["on"] == "99 stocks") & (p["signal"] != "S0")]
    p["s"] = p["signal"] + np.where(p["size"] == 0.01, " (1%)", " (" + (100 * p["size"]).round(1).astype(str) + "%)")
    order = list(dict.fromkeys(p["s"]))[::-1]
    fig, a = plt.subplots(figsize=(10, 6.4))
    y = np.arange(len(order))
    for m, c, d, n in (("linear", AQUA, 0.22, "곱 없음"), ("static", BLUE, 0.0, "정적 GL-CHIN"), ("temporal", ORANGE, -0.22, "인코더 GL-CHIN")):
        q = p[p["model"] == m].set_index("s").loc[order]
        a.plot(q["recovery"].clip(lower=-1), y + d, "o", color=c, ms=8, mec="white", mew=1.5, label=n)
    q = p[p["model"].isin(["ceiling_linear", "ceiling_pairs"])].groupby("s")["recovery"].max().reindex(order)
    a.plot(q.clip(lower=-1), y, "|", color=INK, ms=20, mew=2, label="잡음 없이 학습한 정적 형태 (곱 없음/있음 중 나은 쪽)")
    a.axvline(0, color=GREY, lw=1), a.axvline(0.5, color=GREY, lw=1, ls=":"), a.set_yticks(y, order), a.set_xlabel("회수율 (1 = 심은 신호를 모두 찾음, 0보다 작으면 예측하지 않는 것보다 나쁨)")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9)
    fig.suptitle("가짜 신호별 회수율 (99종목, 구간 3개 × 난수 3벌)", x=0.01, ha="left")
    save(fig, "planted")


if __name__ == "__main__":
    for f in (variants, windows, pieces, penalty, drift, lags, planted):
        try:
            f()
        except FileNotFoundError as e:
            print("missing", e)
