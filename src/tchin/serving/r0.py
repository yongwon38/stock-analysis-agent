"""R0 for the daily job: historical mean + shrunk linear correction from 14 numbers of three series. No torch.

The model file is written once by ``src.tchin.ra.freeze``. R0 gives a mean only; the spread around it (scale, df) is
the served GARCH-t's of the same day (a serving choice, not part of the RA-TCHIN paper). On the development windows it
covered better than a constant spread from R0's past errors at every horizon.

# REQ: RA-SPEC-§3, RA-SPEC-§4, SPEC-§1.2-02, SPEC-§1.2-03, SPEC-§1.2-05
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tchin.data.features import _xnys_sessions, load_features_config, make_features
from src.tchin.data.point_in_time import align_point_in_time, load_contract, load_max_ages
from src.tchin.ra.shortcuts import MARKET, SECTOR, apply_scaler, shortcuts
from src.tchin.serving import predict

KOSPI, SOX = "index_kospi_close", "index_sox_close"
WINDOW = 20  # the longest statistic among the inputs


def columns(symbol: str) -> list[str]:
    return [*predict.columns(symbol), KOSPI, SOX]


def frame(raw: pd.DataFrame) -> pd.DataFrame:
    """The training features of the three series, by the same alignment and return rules."""
    cfg = load_features_config()
    return make_features(align_point_in_time(raw, load_contract(), max_age=cfg.max_age_default, max_ages=load_max_ages()), cfg)


def inputs(raw: pd.DataFrame) -> pd.DataFrame:
    f = frame(raw)
    return shortcuts(f, list(f.columns)).set_index(f.index)


def check(raw: pd.DataFrame, day: pd.Timestamp, days: pd.DatetimeIndex, runs: pd.DataFrame) -> None:
    """Every index value the inputs of ``day`` need must be there. Samsung is checked by ``predict.check``."""
    if not predict.confirmed(day, runs):
        raise predict.Refused(f"{day.date()} 장이 끝난 뒤 받은 지수 자료가 없어요.")
    need = days[days <= day][-(WINDOW + 1):]
    us = _xnys_sessions()
    us = us[(us >= us[us < need[0]][-1]) & (us < day)]  # sessions that closed before the cutoff
    for col, name, want in ((KOSPI, "코스피", need), (SOX, "필라델피아 반도체 지수", us)):
        gap = want.difference(raw.index[raw[col].notna()])
        if len(gap):
            raise predict.Refused(f"{gap[-1].date()} {name} 자료가 비어 있어요.")


def forecast(model: dict, raw: pd.DataFrame, day: pd.Timestamp, cfg: dict, spread: list[dict]) -> list[dict]:
    """One row per horizon; ``spread``: the GARCH-t rows of ``day``. Rows after ``day`` are cut first."""
    raw = raw.loc[:day]
    z = inputs(raw)
    if list(z.columns) != model["z"] or z.index[-1] != day:
        raise predict.Refused("모델의 입력을 만들지 못했어요.")
    x = z.iloc[-1:].to_numpy(float)
    if not np.isfinite(x).all():
        raise predict.Refused("모델 입력 중 빈 값이 있어요.")
    s = {k: np.array(v) for k, v in model["scaler"].items()}
    wide = {r["horizon"]: r for r in spread}
    base, out = float(raw.loc[day, f"kr_{cfg['symbol']}_close"]), []
    for h, m in model["horizons"].items():
        loc = m["hist_mean"] + float((apply_scaler(x, s) @ np.array(m["beta"]))[0])
        out.append(predict.row(int(h), base, loc, wide[int(h)]["scale"], wide[int(h)]["df"], cfg))
    return out


__all__ = ["MARKET", "SECTOR", "check", "columns", "forecast", "inputs"]
