from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import pandas as pd
import yfinance as yf

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.base_wide_provider import (
    WideMarketDataProvider,
)


class YFinanceWideMarketDataProvider(WideMarketDataProvider):
    """Wide-table adapter for free yfinance historical data."""

    @property
    def source_name(self) -> str:
        return "yfinance"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        supported = [
            column
            for column in columns
            if column.provider_symbol
            and column.primary_provider == self.source_name
            and column.field_name in {"close", "volume", "yield", "open", "high", "low"}
        ]
        unsupported = [column for column in columns if column not in supported]
        missing = [
            MarketDataMissing(
                trade_date=start_date,
                column_name=column.column_name,
                reason="provider_empty",
                provider=self.source_name,
                message="YFinance provider only stores configured close/volume/yield/open/high/low columns.",
            )
            for column in unsupported
        ]
        if not supported:
            return [], missing

        columns_by_symbol: dict[str, list[MarketDataColumn]] = defaultdict(list)
        for column in supported:
            columns_by_symbol[column.provider_symbol or ""].append(column)

        points: list[MarketDataPoint] = []
        for symbol, symbol_columns in columns_by_symbol.items():
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date + timedelta(days=1),
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                missing.extend(
                    MarketDataMissing(
                        trade_date=start_date,
                        column_name=column.column_name,
                        reason="provider_empty",
                        provider=self.source_name,
                        message=f"No yfinance historical rows returned for {symbol}.",
                    )
                    for column in symbol_columns
                )
                continue
            points.extend(_frame_to_points(df, symbol_columns, self.source_name))
        return points, missing


_YF_FIELD = {"volume": "Volume", "open": "Open", "high": "High", "low": "Low"}


def _frame_to_points(
    df: pd.DataFrame,
    columns: list[MarketDataColumn],
    source: str,
) -> list[MarketDataPoint]:
    points: list[MarketDataPoint] = []
    for dt, row in df.iterrows():
        trade_date = dt.date() if hasattr(dt, "date") else dt
        for column in columns:
            value = _row_value(row, _YF_FIELD.get(column.field_name, "Close"))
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


def _row_value(row: pd.Series, field: str) -> float | None:
    value: Any
    if field in row:
        value = row[field]
    else:
        matches = [key for key in row.index if isinstance(key, tuple) and key[0] == field]
        if not matches:
            return None
        value = row[matches[0]]
    if isinstance(value, pd.Series):
        value = value.dropna().iloc[0] if not value.dropna().empty else None
    if value is None:
        return None
    if pd.isna(value):
        return None
    return float(value)
