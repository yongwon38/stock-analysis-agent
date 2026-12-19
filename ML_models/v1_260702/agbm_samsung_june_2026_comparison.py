from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "agbm_samsung_outputs"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions_test.csv"
CSV_PATH = OUTPUT_DIR / "june_2026_rolling_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "june_2026_comparison_report.md"
PLOT_PATH = OUTPUT_DIR / "june_2026_actual_vs_predicted_price.png"
METRICS_PATH = OUTPUT_DIR / "june_2026_metrics.json"


def load_prices() -> pd.DataFrame:
    load_dotenv(ROOT.parent / ".env", encoding="utf-8-sig")
    load_dotenv(ROOT.parent / ".env.local", encoding="utf-8-sig", override=False)
    database_url = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("SUPABASE_DB_URL or DATABASE_URL is required.")

    with psycopg.connect(database_url, prepare_threshold=None) as conn:
        conn.execute("BEGIN READ ONLY")
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT trade_date, kr_005930_close
                FROM market_data_daily_wide
                WHERE trade_date BETWEEN DATE '2026-05-01' AND DATE '2026-07-02'
                ORDER BY trade_date
                """
            )
            rows = cur.fetchall()
        conn.execute("ROLLBACK")

    prices = pd.DataFrame(rows, columns=["target_date", "actual_close"])
    prices["target_date"] = pd.to_datetime(prices["target_date"])
    prices["actual_close"] = prices["actual_close"].astype(float)
    return prices


def direction_label(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "missing"
    if value > 0:
        return "up"
    if value < 0:
        return "down"
    return "flat"


def r_square(y_true: pd.Series, y_pred: pd.Series) -> float:
    y = y_true.to_numpy(dtype=float)
    yhat = y_pred.to_numpy(dtype=float)
    denom = np.sum((y - np.mean(y)) ** 2)
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - yhat) ** 2) / denom)


def build_comparison() -> tuple[pd.DataFrame, dict[str, float | int | list[str]]]:
    if not PREDICTIONS_PATH.exists():
        raise RuntimeError(f"Missing prediction file: {PREDICTIONS_PATH}")

    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["target_date"])
    june = predictions[
        (predictions["target_date"] >= "2026-06-01")
        & (predictions["target_date"] < "2026-07-01")
    ].copy()
    if june.empty:
        raise RuntimeError("No June 2026 predictions found in predictions_test.csv.")

    prices = load_prices()
    june = june.merge(prices, on="target_date", how="left")
    june["previous_close"] = june["actual_close"] / np.exp(june["y_true"])
    june["predicted_close"] = june["previous_close"] * np.exp(june["mu"])
    june["actual_return"] = june["y_true"]
    june["predicted_return"] = june["mu"]
    june["actual_close_direction"] = (june["actual_close"] - june["previous_close"]).map(direction_label)
    june["predicted_close_direction"] = (june["predicted_close"] - june["previous_close"]).map(direction_label)
    june["actual_direction"] = june["actual_close_direction"]
    june["predicted_direction"] = june["predicted_close_direction"]
    june["direction_correct"] = (june["actual_direction"] == june["predicted_direction"]).astype("boolean")
    june.loc[june["actual_direction"].isin(["flat", "missing"]), "direction_correct"] = pd.NA
    june["abs_price_error"] = (june["actual_close"] - june["predicted_close"]).abs()
    june["pct_price_error"] = june["abs_price_error"] / june["actual_close"]

    price_eval = june.dropna(subset=["actual_close", "predicted_close"])
    direction_eval = june[
        june["actual_direction"].isin(["up", "down"])
        & june["predicted_direction"].isin(["up", "down"])
    ].copy()

    price_errors = price_eval["actual_close"] - price_eval["predicted_close"]
    actual_up = direction_eval["actual_direction"] == "up"
    actual_down = direction_eval["actual_direction"] == "down"
    predicted_up = direction_eval["predicted_direction"] == "up"
    predicted_down = direction_eval["predicted_direction"] == "down"
    up_recall = float((actual_up & predicted_up).sum() / actual_up.sum()) if actual_up.sum() else float("nan")
    down_recall = (
        float((actual_down & predicted_down).sum() / actual_down.sum())
        if actual_down.sum()
        else float("nan")
    )
    up_precision = (
        float((actual_up & predicted_up).sum() / predicted_up.sum())
        if predicted_up.sum()
        else float("nan")
    )
    down_precision = (
        float((actual_down & predicted_down).sum() / predicted_down.sum())
        if predicted_down.sum()
        else float("nan")
    )
    metrics: dict[str, float | int | list[str]] = {
        "prediction_rows": int(len(june)),
        "price_eval_rows": int(len(price_eval)),
        "direction_eval_rows": int(len(direction_eval)),
        "close_r_square": r_square(price_eval["actual_close"], price_eval["predicted_close"]),
        "close_rmse": float(np.sqrt(np.mean(price_errors**2))),
        "close_mae": float(price_eval["abs_price_error"].mean()),
        "close_mape": float(price_eval["pct_price_error"].mean()),
        "return_r_square": r_square(direction_eval["actual_return"], direction_eval["predicted_return"]),
        "close_directional_accuracy_reference": float(direction_eval["direction_correct"].mean()),
        "close_up_recall": up_recall,
        "close_down_recall": down_recall,
        "close_up_precision": up_precision,
        "close_down_precision": down_precision,
        "correct_direction_days": int(direction_eval["direction_correct"].sum()),
        "actual_up_days": int(actual_up.sum()),
        "actual_down_days": int(actual_down.sum()),
        "predicted_up_days": int(predicted_up.sum()),
        "predicted_down_days": int(predicted_down.sum()),
        "true_up_predicted_up": int((actual_up & predicted_up).sum()),
        "true_down_predicted_down": int((actual_down & predicted_down).sum()),
        "missing_actual_close_dates": [
            d.strftime("%Y-%m-%d") for d in june.loc[june["actual_close"].isna(), "target_date"]
        ],
        "flat_or_zero_actual_return_dates": [
            d.strftime("%Y-%m-%d") for d in june.loc[june["actual_direction"] == "flat", "target_date"]
        ],
    }

    columns = [
        "target_date",
        "previous_close",
        "actual_close",
        "predicted_close",
        "actual_return",
        "predicted_return",
        "actual_direction",
        "predicted_direction",
        "actual_close_direction",
        "predicted_close_direction",
        "direction_correct",
        "abs_price_error",
        "pct_price_error",
    ]
    return june[columns], metrics


def save_plot(comparison: pd.DataFrame) -> None:
    plot_df = comparison.dropna(subset=["actual_close", "predicted_close"]).copy()
    plt.figure(figsize=(11, 5))
    plt.plot(plot_df["target_date"], plot_df["actual_close"], marker="o", label="Actual close")
    plt.plot(plot_df["target_date"], plot_df["predicted_close"], marker="o", label="Predicted close")
    plt.title("Samsung Electronics: rolling one-step predictions, June 2026")
    plt.xlabel("Target date")
    plt.ylabel("KRW")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()


def make_report(comparison: pd.DataFrame, metrics: dict[str, float | int | list[str]]) -> str:
    display_df = comparison.copy()
    for col in ["previous_close", "actual_close", "predicted_close", "abs_price_error"]:
        display_df[col] = display_df[col].round(0)
    for col in ["actual_return", "predicted_return", "pct_price_error"]:
        display_df[col] = display_df[col].round(6)
    display_df["target_date"] = pd.to_datetime(display_df["target_date"]).dt.strftime("%Y-%m-%d")

    return "\n".join(
        [
            "# 2026년 6월 삼성전자 Rolling 1일 예측 비교",
            "",
            "## 요약",
            "- 기존 AGBM-t 모델의 `predictions_test.csv`를 사용했다.",
            "- 각 행은 직전 60일 window를 하루씩 밀어 다음 1거래일 로그수익률을 예측한 결과다.",
            "- 예측 종가는 `previous_close * exp(predicted_return)`로 환산했다.",
            "",
            "## 성능",
            f"- 6월 예측 row: {metrics['prediction_rows']}개",
            f"- 종가 R² 평가 row: {metrics['price_eval_rows']}개",
            f"- 종가 방향 평가 row: {metrics['direction_eval_rows']}개",
            f"- 종가 기준 R²: {metrics['close_r_square']:.4f}",
            f"- 종가 RMSE: {metrics['close_rmse']:.0f}원",
            f"- 종가 MAE: {metrics['close_mae']:.0f}원",
            f"- 종가 MAPE: {metrics['close_mape']:.2%}",
            f"- 상승 recall: {metrics['close_up_recall']:.2%} "
            f"({metrics['true_up_predicted_up']}/{metrics['actual_up_days']}일)",
            f"- 하락 recall: {metrics['close_down_recall']:.2%} "
            f"({metrics['true_down_predicted_down']}/{metrics['actual_down_days']}일)",
            f"- 상승 precision: {metrics['close_up_precision']:.2%} "
            f"({metrics['true_up_predicted_up']}/{metrics['predicted_up_days']}일)",
            f"- 하락 precision: {metrics['close_down_precision']:.2%} "
            f"({metrics['true_down_predicted_down']}/{metrics['predicted_down_days']}일)",
            f"- 참고용 방향 accuracy: {metrics['close_directional_accuracy_reference']:.2%} "
            f"({metrics['correct_direction_days']}/{metrics['direction_eval_rows']}일)",
            f"- 참고용 수익률 기준 R²: {metrics['return_r_square']:.4f}",
            "",
            "## 해석",
            "- 종가 기준 R²가 음수이므로 실제 종가 수준을 단순 평균보다 잘 설명하지 못했다.",
            "- 상승 recall은 실제 상승일을 얼마나 놓치지 않았는지, 하락 recall은 실제 하락일을 얼마나 놓치지 않았는지를 뜻한다.",
            "- 상승 precision은 상승이라고 예측한 날 중 실제 상승한 비율, 하락 precision은 하락이라고 예측한 날 중 실제 하락한 비율이다.",
            "- 두 recall을 함께 봐야 모델이 한쪽 방향으로만 치우쳐 맞힌 것인지 확인할 수 있다.",
            "- 이 결과는 기존 전체 test 해석과 일관되게, 현재 모델이 point forecast보다 분포/위험 범위 예측에 더 적합하다는 뜻이다.",
            "",
            "## 제외/주의 날짜",
            f"- 실제 종가 결측 날짜: {', '.join(metrics['missing_actual_close_dates']) or '없음'}",
            f"- 실제 수익률 0으로 방향 평가에서 제외한 날짜: {', '.join(metrics['flat_or_zero_actual_return_dates']) or '없음'}",
            "",
            "## 일별 결과",
            display_df.to_markdown(index=False),
            "",
        ]
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison, metrics = build_comparison()
    csv_path = CSV_PATH
    try:
        comparison.to_csv(csv_path, index=False, encoding="utf-8")
    except PermissionError:
        csv_path = OUTPUT_DIR / f"june_2026_rolling_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        comparison.to_csv(csv_path, index=False, encoding="utf-8")
        metrics["csv_write_note"] = f"{CSV_PATH.name} was locked; wrote {csv_path.name} instead."
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    save_plot(comparison)
    REPORT_PATH.write_text(make_report(comparison, metrics), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {PLOT_PATH}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
