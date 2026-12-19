import calendar
import os
import time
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


class KISNightFuturesProvider(WideMarketDataProvider):
    """Collect KOSPI 200 night-session minute bars and aggregate daily OHLCV.

    KRX assigns the session that runs from 18:00 through 06:00 to the business
    date on which the session ends. KIS returns that business date in
    ``stck_bsop_date``; this provider preserves it as ``trade_date``.

    Only quotation endpoints are used. Account, order, and trading endpoints
    are deliberately outside this provider.
    """

    TIME_CHART_PATH = "/uapi/domestic-futureoption/v1/quotations/inquire-time-fuopchartprice"
    TOKEN_PATH = "/oauth2/tokenP"
    TIME_CHART_TR_ID = "FHKIF03020200"
    KRX_NIGHT_LAUNCH_TRADE_DATE = date(2025, 6, 10)
    SUPPORTED_FIELDS = {"open", "high", "low", "close", "volume"}

    def __init__(
        self,
        *,
        base_url: str | None = None,
        request_timeout: int = 30,
        throttle_seconds: float = 0.15,
        max_pages_per_session: int = 10,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("KIS_BASE_URL")
            or "https://openapi.koreainvestment.com:9443"
        ).rstrip("/")
        self.request_timeout = request_timeout
        self.throttle_seconds = throttle_seconds
        self.max_pages_per_session = max_pages_per_session
        self._access_token: str | None = os.getenv("KIS_ACCESS_TOKEN")

    @property
    def source_name(self) -> str:
        return "kis_night_futures"

    def fetch(
        self,
        columns: list[MarketDataColumn],
        start_date: date,
        end_date: date,
    ) -> tuple[list[MarketDataPoint], list[MarketDataMissing]]:
        if end_date < start_date:
            raise ValueError("end_date must be on or after start_date")

        supported = [
            column
            for column in columns
            if column.category == "future"
            and column.primary_provider == self.source_name
            and column.provider_symbol == "KOSPI200_FRONT"
            and column.field_name in self.SUPPORTED_FIELDS
        ]
        unsupported = [column for column in columns if column not in supported]
        missing = [
            _missing(
                start_date,
                column,
                "provider_empty",
                self.source_name,
                "Column is not a supported KOSPI 200 night-futures OHLCV field.",
            )
            for column in unsupported
        ]
        if not supported:
            return [], missing

        app_key = _env_first("KIS_APP_KEY", "KIS_APPKEY", "KIS_API_KEY", "APP_KEY")
        app_secret = _env_first(
            "KIS_APP_SECRET", "KIS_APPSECRET", "KIS_API_SECRET", "APP_SECRET"
        )
        if not app_key or not app_secret:
            missing.extend(
                _missing(
                    start_date,
                    column,
                    "api_error",
                    self.source_name,
                    "KIS_APP_KEY and KIS_APP_SECRET are required.",
                )
                for column in supported
            )
            return [], missing

        token = self._get_access_token(app_key, app_secret)
        points: list[MarketDataPoint] = []
        current = start_date
        while current <= end_date:
            if current < self.KRX_NIGHT_LAUNCH_TRADE_DATE:
                missing.extend(
                    _missing(
                        current,
                        column,
                        "not_listed",
                        self.source_name,
                        "KRX in-house night session was not available for this trade date.",
                    )
                    for column in supported
                )
                current += timedelta(days=1)
                continue

            symbol = kospi200_front_contract(current)
            try:
                rows = self._fetch_session_bars(
                    app_key=app_key,
                    app_secret=app_secret,
                    access_token=token,
                    symbol=symbol,
                    trade_date=current,
                )
                values = aggregate_night_session(rows)
            except Exception as exc:
                missing.extend(
                    _missing(
                        current,
                        column,
                        "api_error",
                        self.source_name,
                        f"KIS night-session fetch failed for {symbol}: {exc}",
                    )
                    for column in supported
                )
                current += timedelta(days=1)
                continue

            if values is None:
                missing.extend(
                    _missing(
                        current,
                        column,
                        "provider_empty",
                        self.source_name,
                        f"No KIS night-session minute rows returned for {symbol}.",
                    )
                    for column in supported
                )
            else:
                for column in supported:
                    points.append(
                        MarketDataPoint(
                            trade_date=current,
                            column_name=column.column_name,
                            value=values[column.field_name],
                            source=self.source_name,
                        )
                    )
            current += timedelta(days=1)
        return points, missing

    def _get_access_token(self, app_key: str, app_secret: str) -> str:
        if self._access_token:
            return self._access_token
        response = requests.post(
            self._url(self.TOKEN_PATH),
            json={
                "grant_type": "client_credentials",
                "appkey": app_key,
                "appsecret": app_secret,
            },
            timeout=self.request_timeout,
        )
        payload = _json_payload(response)
        token = payload.get("access_token")
        if not token:
            raise RuntimeError(
                f"KIS token response did not include access_token: {_safe_kis_message(payload)}"
            )
        self._access_token = str(token)
        return self._access_token

    def _fetch_session_bars(
        self,
        *,
        app_key: str,
        app_secret: str,
        access_token: str,
        symbol: str,
        trade_date: date,
    ) -> list[dict[str, Any]]:
        cursor_rank = 12 * 60
        rows_by_rank: dict[int, dict[str, Any]] = {}
        seen_cursors: set[int] = set()

        for _ in range(self.max_pages_per_session):
            if cursor_rank in seen_cursors:
                break
            seen_cursors.add(cursor_rank)
            page = self._fetch_minute_page(
                app_key=app_key,
                app_secret=app_secret,
                access_token=access_token,
                symbol=symbol,
                trade_date=trade_date,
                input_hour=_rank_to_hhmmss(cursor_rank),
            )
            page_ranks: list[int] = []
            for row in page:
                row_date = _parse_yyyymmdd(row.get("stck_bsop_date"))
                rank = _night_minute_rank(row.get("stck_cntg_hour"))
                if row_date == trade_date and rank is not None:
                    rows_by_rank[rank] = row
                    page_ranks.append(rank)

            if not page_ranks:
                break
            oldest_rank = min(page_ranks)
            if oldest_rank <= 0:
                break
            next_cursor = oldest_rank - 1
            if next_cursor >= cursor_rank:
                break
            cursor_rank = next_cursor
            if self.throttle_seconds:
                time.sleep(self.throttle_seconds)

        return [rows_by_rank[rank] for rank in sorted(rows_by_rank)]

    def _fetch_minute_page(
        self,
        *,
        app_key: str,
        app_secret: str,
        access_token: str,
        symbol: str,
        trade_date: date,
        input_hour: str,
    ) -> list[dict[str, Any]]:
        response = requests.get(
            self._url(self.TIME_CHART_PATH),
            headers={
                "authorization": f"Bearer {access_token}",
                "appkey": app_key,
                "appsecret": app_secret,
                "tr_id": self.TIME_CHART_TR_ID,
                "custtype": "P",
            },
            params={
                "FID_COND_MRKT_DIV_CODE": "F",
                "FID_INPUT_ISCD": symbol,
                "FID_HOUR_CLS_CODE": "60",
                "FID_PW_DATA_INCU_YN": "Y",
                "FID_FAKE_TICK_INCU_YN": "N",
                "FID_INPUT_DATE_1": trade_date.strftime("%Y%m%d"),
                "FID_INPUT_HOUR_1": input_hour,
            },
            timeout=self.request_timeout,
        )
        payload = _json_payload(response)
        if str(payload.get("rt_cd", "0")) != "0":
            raise RuntimeError(_safe_kis_message(payload))
        output = payload.get("output2") or []
        if not isinstance(output, list):
            return []
        return [row for row in output if isinstance(row, dict)]

    def _url(self, path: str) -> str:
        lowered = path.lower()
        if "order" in lowered or "trading" in lowered:
            raise RuntimeError("KIS order/trading endpoints are blocked in this project.")
        return f"{self.base_url}{path}"


def aggregate_night_session(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    parsed: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        rank = _night_minute_rank(row.get("stck_cntg_hour"))
        if rank is not None:
            parsed.append((rank, row))
    if not parsed:
        return None
    parsed.sort(key=lambda item: item[0])

    first = parsed[0][1]
    last = parsed[-1][1]
    open_value = _to_float(first.get("futs_oprc"))
    close_value = _to_float(last.get("futs_prpr"))
    highs = [_to_float(row.get("futs_hgpr")) for _, row in parsed]
    lows = [_to_float(row.get("futs_lwpr")) for _, row in parsed]
    volumes = [_to_float(row.get("cntg_vol")) for _, row in parsed]
    valid_highs = [value for value in highs if value is not None]
    valid_lows = [value for value in lows if value is not None]
    valid_volumes = [value for value in volumes if value is not None]
    if open_value is None or close_value is None or not valid_highs or not valid_lows:
        return None
    return {
        "open": open_value,
        "high": max(valid_highs),
        "low": min(valid_lows),
        "close": close_value,
        "volume": sum(valid_volumes),
    }


def kospi200_front_contract(trade_date: date) -> str:
    override = os.getenv("KIS_KOSPI200_FUTURES_SYMBOL")
    if override:
        return override.strip()

    for year in (trade_date.year, trade_date.year + 1):
        for month in (3, 6, 9, 12):
            expiry = _second_thursday(year, month)
            if trade_date <= expiry:
                return f"A01{year % 10}{month:02d}"
    raise RuntimeError(f"Could not resolve KOSPI 200 front contract for {trade_date}")


def _second_thursday(year: int, month: int) -> date:
    first_weekday, _ = calendar.monthrange(year, month)
    first_thursday = 1 + (calendar.THURSDAY - first_weekday) % 7
    return date(year, month, first_thursday + 7)


def _night_minute_rank(value: Any) -> int | None:
    text = str(value or "").zfill(6)
    if len(text) != 6 or not text.isdigit():
        return None
    hour = int(text[:2])
    minute = int(text[2:4])
    if minute >= 60:
        return None
    if hour >= 18 and hour <= 23:
        return (hour - 18) * 60 + minute
    if hour >= 0 and hour <= 6:
        return 6 * 60 + hour * 60 + minute
    return None


def _rank_to_hhmmss(rank: int) -> str:
    bounded = max(0, min(rank, 12 * 60))
    if bounded < 6 * 60:
        hour = 18 + bounded // 60
        minute = bounded % 60
    else:
        after_midnight = bounded - 6 * 60
        hour = after_midnight // 60
        minute = after_midnight % 60
    return f"{hour:02d}{minute:02d}00"


def _json_payload(response: requests.Response) -> dict[str, Any]:
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("KIS response was not a JSON object.")
    return payload


def _safe_kis_message(payload: dict[str, Any]) -> str:
    message = (
        payload.get("msg1")
        or payload.get("error_description")
        or payload.get("msg_cd")
        or "unknown error"
    )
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
