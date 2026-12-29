"""Figures of FD-GL-CHIN from its csv files.  python -m experiments.fd_gl_chin.figures"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from experiments.gl_chin_diagnosis.figures import AQUA, BLUE, GREY, INK, ORANGE, plt
from src.tchin.gl.run_fd_gl import OUT

NAME = {"M0": "R0 (선형, CHIN 아님)", "static": "정적 GL-CHIN (40개 입력)", "M1": "M1 종목별 24개 + 곱 276개", "M2": "M2 = M1 + 민감도×충격 12개", "M3": "M3 시장 잔차 학습", "M4": "M4 = M3 + 축소한 시장 예측",
        "M5": "M5 = M4 + 그룹별 부분 공유", "M6": "M6 = R0 + 공동 잔차 보정"}


def save(fig, name: str) -> None:
    (OUT / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def gains(t: pd.DataFrame) -> None:
    order = list(NAME)[::-1]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.6), sharey=True)
    for row, who in zip(ax, ("99 stocks", "Samsung"), strict=True):
        for a, h in zip(row, (1, 5, 20), strict=True):
            q = t[(t["on"] == who) & (t["h"] == h) & (t["against"] == "past mean")].set_index("model").loc[[f"{m}/A" for m in order]]
            y, c = np.arange(len(order)), [ORANGE if m == "M0" else GREY if m == "static" else BLUE for m in order]
            a.hlines(y, 100 * q["lo"], 100 * q["hi"], color=c, lw=2)
            a.scatter(100 * q["gain"], y, color=c, s=64, edgecolor="white", lw=1.5, zorder=3)
            a.axvline(0, color=GREY, lw=1), a.set_yticks(y, [NAME[m] for m in order]), a.set_title(f"{'99종목' if who == '99 stocks' else '삼성전자'}, {h}일 뒤", loc="left")
    for a in ax[1]:
        a.set_xlabel("과거 평균보다 줄어든 오차 (%)")
    fig.suptitle("과거 평균과 비교한 오차 감소 (점: 평균, 선: 보정 전 95% 구간, 오른쪽이 개선)", x=0.01, ha="left")
    save(fig, "gains")


def windows() -> None:
    b = pd.read_csv(OUT / "by_window.csv")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for a, who, two in zip(ax, ("99 stocks", "Samsung"), (("static/A", "M4/A"), ("M0/A", "M6/A")), strict=True):
        for m, c, d in zip(two, (ORANGE, BLUE), (-0.2, 0.2), strict=True):
            q = b[(b["h"] == 1) & (b["on"] == who) & (b["model"] == m)].sort_values("window")
            a.bar(q["window"] + d, 100 * q["r2"], 0.36, color=c, label=NAME[m[:-2]])
        a.axhline(0, color=GREY, lw=1), a.set_ylabel("1일 R² (%)"), a.set_title("99종목" if who == "99 stocks" else "삼성전자", loc="left"), a.grid(axis="x", visible=False), a.legend(frameon=False, ncol=2)
    q = b[(b["h"] == 1) & (b["on"] == "Samsung") & (b["model"] == "M0/A")].sort_values("window")
    ax[1].set_xticks(range(17), q["from"].str[:7], fontsize=8, rotation=45), ax[1].set_xlabel("평가 구간의 시작 (각 250거래일)")
    fig.suptitle("1일 예측의 구간별 성적", x=0.01, ha="left")
    save(fig, "by_window")


def strengths() -> None:
    v = pd.read_csv(OUT / "group_strengths.csv")
    v = v[v["way"] == "A"]
    g = {"own_returns": "단기 수익률", "volatility_gap": "변동성·괴리", "macro_sensitivity": "거시지표 민감도", "index_sensitivity": "지수 민감도", "pairs": "상호작용", "intercept": "절편"}
    fig, ax = plt.subplots(2, 3, figsize=(13, 5), sharex=True, sharey=True)
    grid = [0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1]
    cm = LinearSegmentedColormap.from_list("s", ["#efefef", "#84b9f3", "#1757ac"])
    for row, part, n in zip(ax, ("sector", "stock"), ("업종 보정", "종목 보정"), strict=True):
        for a, h in zip(row, (1, 5, 20), strict=True):
            q = v[v["h"] == h].sort_values("window")
            m = np.array([[int(np.argmin(np.abs(np.array(grid) - x))) for x in q[f"{part}_{k}"]] for k in g])
            im = a.imshow(m, cmap=cm, vmin=0, vmax=6, aspect="auto")
            a.set_yticks(range(6), list(g.values())), a.set_xticks(range(0, 17, 4)), a.grid(False), a.set_title(f"{n}, {h}일 뒤", loc="left")
    for a in ax[1]:
        a.set_xlabel("평가 구간")
    fig.suptitle("그룹별로 고른 보정 분산 (진할수록 종목마다 다른 계수를 더 허용)", x=0.01, ha="left")
    fig.tight_layout()
    c = fig.colorbar(im, ax=ax, ticks=range(7))
    c.ax.set_yticklabels([f"{x:g}" for x in grid])
    fig.savefig(OUT / "figures" / "group_strengths.png", bbox_inches="tight")
    plt.close(fig)


def planted() -> None:
    p = pd.concat([pd.read_csv(OUT / "planted_1.csv").assign(n=" (1%)"), pd.read_csv(OUT / "planted_2.csv").assign(n=lambda d: np.where(d["signal"] == "r0_residual", " (1%)", " (3%)"))])
    p = p[(p["on"] == "99 stocks") & ~p["signal"].isin(["S0", "S0 with R0"])]
    n = {"S1": "모든 종목 공통 계수", "S2": "민감도×충격", "S6a": "종목마다 다른 계수", "S7": "절반은 시장 공통 변수", "weak_market": "약한 시장 신호", "other_beta": "실제 베타가 다름", "unstable_market": "해마다 뒤집히는 시장",
         "some_differ": "일부 변수만 계수가 다름", "opposite": "일부 종목은 계수가 반대", "r0_residual": "R0가 못 담는 신호"}
    p["s"] = p["signal"].map(n) + p["n"]
    order = list(dict.fromkeys(p["s"]))[::-1]
    fig, a = plt.subplots(figsize=(10, 6))
    y = pd.Series(range(len(order)), order)
    for m, c, d, label in (("M2", AQUA, 0.2, "M2"), ("M4", BLUE, 0.0, "M4"), ("M4 without market", BLUE, 0.0, None), ("M5 GSL", ORANGE, -0.2, "M5"), ("M6 part added to R0", INK, 0.0, "M6 (R0에 더한 부분)")):
        q = p[p["model"] == m]
        a.scatter(q["recovery"], y[q["s"]] + d, color=c, s=64, edgecolor="white", lw=1.5, label=label, zorder=3)
    a.axvline(0, color=GREY, lw=1), a.axvline(0.5, color=GREY, lw=1, ls=":"), a.set_yticks(y, order), a.set_xlabel("회수율 (1 = 심은 신호를 모두 찾음, 0 = 하나도 못 찾음)")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    fig.suptitle("심어 둔 가짜 신호를 되찾은 비율 (99종목, 5일, 구간 3개 × 난수 3벌)", x=0.01, ha="left")
    save(fig, "planted")


if __name__ == "__main__":
    gains(pd.read_csv(OUT / "comparisons.csv"))
    windows()
    strengths()
    planted()
