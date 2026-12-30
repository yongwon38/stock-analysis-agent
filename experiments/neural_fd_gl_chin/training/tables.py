"""Render report tables directly from exported CSV files, leaving prose intact."""

from pathlib import Path

import pandas as pd

from .analyse import NEW, RAW
from .run import D

REPORT = Path("docs/research/s0/neural_fd_gl_chin_training.md")


def read(name):
    return pd.read_csv(D / (name + ".csv"), dtype={"group": str})


def table(header, items):
    return "\n".join(
        [
            "| " + header + " |",
            "|" + "---|" * (1 + header.count("|")),
            *["| " + " | ".join(map(str, row)) + " |" for row in items],
        ]
    )


def label(m):
    return m.replace("_", " 2-").replace("~", " 보정")


def render():
    s = read("scores").set_index(["group", "part", "model"])
    ci = read("intervals").set_index(["group", "model", "ref", "block"])
    d = read("decisions").set_index(["test", "model"])
    o = read("oracle").set_index(["group", "model"])
    durations = read("duration").set_index("model")
    output = {}

    def interval(g, m, ref, b):
        a = ci.loc[g, m, ref, b]
        return f"[{a.adjlo:+.4f}, {a.adjhi:+.4f}]"

    for group in ["99", "Samsung"]:
        rows = []
        for raw in ["M3", "R0", *RAW]:
            a = s.loc[group, "all", raw]
            cal = raw + "~" if raw in RAW else None
            after = s.loc[group, "all", cal] if cal else None
            rows.append(
                [
                    label(raw),
                    f"{a.r2:.4f}",
                    f"{s.loc[group, 'first8', raw].r2:.4f}",
                    f"{s.loc[group, 'last9', raw].r2:.4f}",
                    f"{s.loc[group, 'without0', raw].r2:.4f}",
                    f"{after.r2:.4f}" if cal else "—",
                    f"{after.vs_raw:+.4f}" if cal else "—",
                    f"{a.vs_M3:+.4f}",
                    f"{a.vs_R0:+.4f}",
                ]
            )
        output["scores" + group] = table(
            "모델 | 전체 | 앞 8 | 뒤 9 | 첫 구간 제외 | 보정 후 | 보정 효과 | M3 대비 | R0 대비",
            rows,
        )
        rows = []
        for m in NEW:
            a = d.loc["training", m]
            ref = m.split("_")[0]
            rows.append(
                [
                    label(m),
                    f"{a.gain if group == '99' else a.samsung:+.4f}",
                    f"{s.loc[group, 'last9', m].vs_parent:+.4f}",
                    interval(group, m, ref, 20),
                    interval(group, m, ref, 60),
                    a.status if group == "99" else a.samsung_status,
                ]
            )
        output["change" + group] = table(
            "모델 | 기존 대비 | 뒤 9 차이 | 20일 보정 구간 | 60일 보정 구간 | 판정", rows
        )
        rows = []
        for m in RAW:
            a = s.loc[group, "all", m]
            b = s.loc[group, "all", m + "~"]
            unit = 100 if group == "Samsung" else 1
            rows.append(
                [
                    label(m),
                    f"{a.sd * unit:.5f} → {b.sd * unit:.5f}",
                    f"{a.slope:.3f} → {b.slope:.3f}",
                    f"{a['corr']:.5f} → {b['corr']:.5f}",
                    f"{a.change_rmse * unit:.6f}",
                    int(a.changed_rows),
                ]
            )
        output["stats" + group] = table(
            "모델 | 예측 표준편차 | 기울기 | 상관 | 변경 RMS | 바뀐 행", rows
        )
    rows = []
    for m in RAW:
        a = d.loc["width", m]
        b = o.loc["99", m]
        rows.append(
            [
                label(m),
                f"{a.gain:+.4f}",
                f"{a.first8:+.4f}",
                f"{a.last9:+.4f}",
                f"{b.alpha:.4f}",
                f"{b.gain:+.4f}",
                f"{a.samsung:+.4f}",
                a.status,
                a.samsung_status,
            ]
        )
    output["width"] = table(
        "모델 | 99종목 개선 | 앞 8 | 뒤 9 | 사후 계수 | 사후 상한 | 삼성 개선 | 판정 | 삼성 판정",
        rows,
    )
    rows = []
    for m in NEW:
        a = durations.loc[m]
        rows.append(
            [
                label(m),
                f"{a.old_mean:.2f}",
                f"{a.new_mean:.2f}",
                int(a.changed),
                f"{a.checked:.2f}",
                f"{a.validation_delta:+.8f}",
            ]
        )
    output["duration"] = table(
        "모델 | 기존 선택 평균 | 새 선택 평균 | 달라진 구간 | 검증 횟수 평균 | 최저 오차 차이 평균",
        rows,
    )
    rows = []
    for g in ("99", "Samsung"):
        for m in RAW:
            rows.append([g, label(m), interval(g, m + "~", m, 20), interval(g, m + "~", m, 60)])
    output["widthCI"] = table("집단 | 모델 | 20일 보정 구간 | 60일 보정 구간", rows)
    rows = []
    for g in ("99", "Samsung"):
        for m in RAW:
            a = s.loc[g, "all", m + "~"]
            rows.append(
                [
                    g,
                    label(m),
                    f"{a.r2:.4f}",
                    f"{s.loc[g, 'first8', m + '~'].r2:.4f}",
                    f"{s.loc[g, 'last9', m + '~'].r2:.4f}",
                    f"{s.loc[g, 'without0', m + '~'].r2:.4f}",
                    f"{a.vs_parent:+.4f}",
                    f"{a.vs_M3:+.4f}",
                    f"{a.vs_R0:+.4f}",
                ]
            )
    output["after"] = table(
        "집단 | 모델 | 전체 | 앞 8 | 뒤 9 | 첫 구간 제외 | 보정한 기존망 대비 | M3 대비 | R0 대비",
        rows,
    )
    return output


def main():
    text = REPORT.read_text(encoding="utf8")
    for key, body in render().items():
        start = f"<!-- {key} -->"
        end = f"<!-- /{key} -->"
        assert text.count(start) == text.count(end) == 1
        text = text.split(start)[0] + start + "\n" + body + "\n" + end + text.split(end)[1]
    REPORT.write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
