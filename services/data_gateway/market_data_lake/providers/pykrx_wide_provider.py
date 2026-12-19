from collections import defaultdict
from datetime import date
from typing import Any

import pandas as pd

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.base_wide_provider import (
    WideMarketDataProvider,
)


class PyKRXWideMarketDataProvider(WideMarketDataProvider):
    """Wide-table adapter for free KRX data via pykrx."""

    @property
    def source_name(self) -> str:
        return "pykrx"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        supported = [
            column
            for column in columns
            if column.primary_provider == self.source_name and column.provider_symbol
        ]
        unsupported = [column for column in columns if column not in supported]
        missing = [
            _missing(start_date, column, self.source_name, "Column is not configured for pykrx.")
            for column in unsupported
        ]

        points: list[MarketDataPoint] = []
        points.extend(self._fetch_stock_prices(supported, start_date, end_date, missing))
        points.extend(self._fetch_stock_flows(supported, start_date, end_date, missing))
        points.extend(self._fetch_indexes(supported, start_date, end_date, missing))
        return points, missing

    def _fetch_stock_prices(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
        missing: list[MarketDataMissing],
    ) -> list[MarketDataPoint]:
        from pykrx import stock as krx

        selected = [
            c
            for c in columns
            if c.category == "stock_price" and c.market == "KR" and c.field_name in {"close", "volume"}
        ]
        columns_by_symbol = _group_by_symbol(selected)
        points: list[MarketDataPoint] = []
        for symbol, symbol_columns in columns_by_symbol.items():
            df = krx.get_market_ohlcv_by_date(_yyyymmdd(start_date), _yyyymmdd(end_date), symbol)
            if df is None or df.empty:
                missing.extend(_missing(start_date, c, self.source_name, f"No pykrx OHLCV rows for {symbol}.") for c in symbol_columns)
                continue
            points.extend(_frame_to_points(df, symbol_columns, self.source_name, {"close": ["종가"], "volume": ["거래량"]}))
        return points

    def _fetch_stock_flows(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
        missing: list[MarketDataMissing],
    ) -> list[MarketDataPoint]:
        from pykrx import stock as krx

        selected = [c for c in columns if c.category == "stock_flow" and c.market == "KR"]
        columns_by_symbol = _group_by_symbol(selected)
        points: list[MarketDataPoint] = []
        field_map = {
            "foreign_net_buy": ["외국인합계", "외국인", "외국계"],
            "institution_net_buy": ["기관합계", "기관"],
            "pension_net_buy": ["연기금 등", "연기금", "연기금등"],
        }
        for symbol, symbol_columns in columns_by_symbol.items():
            df = _get_trading_value_by_date(krx, start_date, end_date, symbol)
            if df is None or df.empty:
                missing.extend(_missing(start_date, c, self.source_name, f"No pykrx investor-flow rows for {symbol}.") for c in symbol_columns)
                continue
            points.extend(_frame_to_points(df, symbol_columns, self.source_name, field_map))
        return points

    def _fetch_indexes(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
        missing: list[MarketDataMissing],
    ) -> list[MarketDataPoint]:
        from pykrx import stock as krx

        selected = [c for c in columns if c.category == "index" and c.market == "KR" and c.field_name == "close"]
        columns_by_symbol = _group_by_symbol(selected)
        points: list[MarketDataPoint] = []
        for symbol, symbol_columns in columns_by_symbol.items():
            df = krx.get_index_ohlcv_by_date(
                _yyyymmdd(start_date),
                _yyyymmdd(end_date),
                symbol,
                name_display=False,
            )
            if df is None or df.empty:
                missing.extend(_missing(start_date, c, self.source_name, f"No pykrx index rows for {symbol}.") for c in symbol_columns)
                continue
            points.extend(_frame_to_points(df, symbol_columns, self.source_name, {"close": ["종가"]}))
        return points


def _get_trading_value_by_date(krx: Any, start_date: date, end_date: date, symbol: str) -> pd.DataFrame:
    try:
        return krx.get_market_trading_value_by_date(
            _yyyymmdd(start_date),
            _yyyymmdd(end_date),
            symbol,
            detail=True,
        )
    except TypeError:
        return krx.get_market_trading_value_by_date(_yyyymmdd(start_date), _yyyymmdd(end_date), symbol)


def _frame_to_points(
    df: pd.DataFrame,
    columns: list[MarketDataColumn],
    source: str,
    field_map: dict[str, list[str]],
) -> list[MarketDataPoint]:
    points: list[MarketDataPoint] = []
    for dt, row in df.iterrows():
        trade_date = dt.date() if hasattr(dt, "date") else dt
        for column in columns:
            value = _row_value(row, field_map.get(column.field_name, []))
            if value is None:
                continue
            points.append(
                MarketDataPoint(
                    trade_date=trade_date,
                    column_name=column.column_name,
                    value=value,
                    source=source,
                )
            )
    return points


def _row_value(row: pd.Series, candidates: list[str]) -> float | None:
    for candidate in candidates:
        if candidate in row and not pd.isna(row[candidate]):
            return float(row[candidate])
    normalized = {_normalize_column_name(str(key)): key for key in row.index}
    for candidate in candidates:
        key = normalized.get(_normalize_column_name(candidate))
        if key is not None and not pd.isna(row[key]):
            return float(row[key])
    return None


def _group_by_symbol(columns: list[MarketDataColumn]) -> dict[str, list[MarketDataColumn]]:
    grouped: dict[str, list[MarketDataColumn]] = defaultdict(list)
    for column in columns:
        if column.provider_symbol:
            grouped[column.provider_symbol].append(column)
    return dict(grouped)


def _missing(
    trade_date: date,
    column: MarketDataColumn,
    provider: str,
    message: str,
) -> MarketDataMissing:
    return MarketDataMissing(
        trade_date=trade_date,
        column_name=column.column_name,
        reason="provider_empty",
        provider=provider,
        message=message,
    )


def _normalize_column_name(value: str) -> str:
    return value.replace(" ", "").replace("_", "").lower()


def _yyyymmdd(value: date) -> str:
    return value.strftime("%Y%m%d")
