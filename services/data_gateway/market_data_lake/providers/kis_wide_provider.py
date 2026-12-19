import os
import time
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import requests

from services.data_gateway.market_data_lake.daily_market_schemas import (
    MarketDataColumn,
    MarketDataMissing,
    MarketDataPoint,
)
from services.data_gateway.market_data_lake.providers.base_wide_provider import (
    WideMarketDataProvider,
)


class KISWideMarketDataProvider(WideMarketDataProvider):
    """Korea Investment Securities Open API adapter for historical quotes.

    This provider intentionally only calls quotation endpoints. It does not
    implement account, order, or trading routes.
    """

    DAILY_ITEM_CHART_PATH = "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
    TOKEN_PATH = "/oauth2/tokenP"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        request_timeout: int = 30,
        throttle_seconds: float = 0.15,
    ) -> None:
        self.base_url = (base_url or os.getenv("KIS_BASE_URL") or "https://openapi.koreainvestment.com:9443").rstrip("/")
        self.request_timeout = request_timeout
        self.throttle_seconds = throttle_seconds
        self._access_token: str | None = os.getenv("KIS_ACCESS_TOKEN")

    @property
    def source_name(self) -> str:
        return "kis"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        app_key = _env_first("KIS_APP_KEY", "KIS_APPKEY", "KIS_API_KEY", "APP_KEY")
        app_secret = _env_first("KIS_APP_SECRET", "KIS_APPSECRET", "KIS_API_SECRET", "APP_SECRET")
        if not app_key or not app_secret:
            return [], [
                _missing(start_date, column, "api_error", self.source_name, "KIS APP_KEY and APP_SECRET are required.")
                for column in columns
            ]

        supported = [
            column
            for column in columns
            if column.category == "stock_price"
            and column.market == "KR"
            and column.provider_symbol
            and column.field_name in {"close", "volume"}
        ]
        unsupported = [column for column in columns if column not in supported]
        missing = [
            _missing(
                start_date,
                column,
                "provider_empty",
                self.source_name,
                "KIS provider currently stores domestic stock close/volume only; this column is not fetched.",
            )
            for column in unsupported
        ]
        if not supported:
            return [], missing

        token = self._get_access_token(app_key, app_secret)
        columns_by_symbol: dict[str, list[MarketDataColumn]] = defaultdict(list)
        for column in supported:
            columns_by_symbol[column.provider_symbol or ""].append(column)

        points: list[MarketDataPoint] = []
        for symbol, symbol_columns in columns_by_symbol.items():
            rows = self._fetch_daily_item_chart(
                app_key=app_key,
                app_secret=app_secret,
                access_token=token,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if not rows:
                missing.extend(
                    _missing(start_date, column, "provider_empty", self.source_name, f"No KIS historical rows returned for {symbol}.")
                    for column in symbol_columns
                )
                continue
            points.extend(_rows_to_points(rows, symbol_columns, self.source_name))
            if self.throttle_seconds:
                time.sleep(self.throttle_seconds)
        return points, missing

    def _get_access_token(self, app_key: str, app_secret: str) -> str:
        if self._access_token:
            return self._access_token
        response = requests.post(
            self._url(self.TOKEN_PATH),
            json={"grant_type": "client_credentials", "appkey": app_key, "appsecret": app_secret},
            timeout=self.request_timeout,
        )
        payload = _json_payload(response)
        token = payload.get("access_token")
        if not token:
            raise RuntimeError(f"KIS token response did not include access_token: {_safe_kis_message(payload)}")
        self._access_token = str(token)
        return self._access_token

    def _fetch_daily_item_chart(
        self,
        *,
        app_key: str,
        app_secret: str,
        access_token: str,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for chunk_start, chunk_end in _date_chunks(start_date, end_date):
            params = {
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": symbol,
                "FID_INPUT_DATE_1": chunk_start.strftime("%Y%m%d"),
                "FID_INPUT_DATE_2": chunk_end.strftime("%Y%m%d"),
                "FID_PERIOD_DIV_CODE": "D",
                "FID_ORG_ADJ_PRC": "0",
            }
            response = requests.get(
                self._url(self.DAILY_ITEM_CHART_PATH),
                headers={
                    "authorization": f"Bearer {access_token}",
                    "appkey": app_key,
                    "appsecret": app_secret,
                    "tr_id": "FHKST03010100",
                    "custtype": "P",
                },
                params=params,
                timeout=self.request_timeout,
            )
            payload = _json_payload(response)
            if str(payload.get("rt_cd", "0")) != "0":
                raise RuntimeError(f"KIS daily chart failed for {symbol}: {_safe_kis_message(payload)}")
            output = payload.get("output2") or []
            if isinstance(output, list):
                rows.extend(row for row in output if isinstance(row, dict))
            if self.throttle_seconds:
                time.sleep(self.throttle_seconds)
        return rows

    def _url(self, path: str) -> str:
        if "order" in path.lower() or "trading" in path.lower():
            raise RuntimeError("KIS order/trading endpoints are blocked in this project.")
        return f"{self.base_url}{path}"


def _rows_to_points(rows: list[dict[str, Any]], columns: list[MarketDataColumn], source: str) -> list[MarketDataPoint]:
    points: list[MarketDataPoint] = []
    for row in rows:
        trade_date = _parse_yyyymmdd(row.get("stck_bsop_date"))
        if trade_date is None:
            continue
        for column in columns:
            raw_value = row.get("stck_clpr") if column.field_name == "close" else row.get("acml_vol")
            value = _to_float(raw_value)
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


def _date_chunks(start_date: date, end_date: date, days: int = 90) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(cursor + timedelta(days=days - 1), end_date)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def _json_payload(response: requests.Response) -> dict[str, Any]:
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("KIS response was not a JSON object.")
    return payload


def _safe_kis_message(payload: dict[str, Any]) -> str:
    message = payload.get("msg1") or payload.get("error_description") or payload.get("msg_cd") or "unknown error"
    return str(message)


def _env_first(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def _parse_yyyymmdd(value: Any) -> date | None:
    text = str(value or "")
    if len(text) != 8 or not text.isdigit():
        return None
    return date(int(text[:4]), int(text[4:6]), int(text[6:8]))


def _to_float(value: Any) -> float | None:
    try:
        return float(Decimal(str(value).replace(",", "")))
    except (InvalidOperation, ValueError):
        return None


def _missing(
    trade_date: date,
    column: MarketDataColumn,
    reason: str,
    provider: str,
    message: str,
) -> MarketDataMissing:
    return MarketDataMissing(
        trade_date=trade_date,
        column_name=column.column_name,
        reason=reason,  # type: ignore[arg-type]
        provider=provider,
        message=message,
    )
