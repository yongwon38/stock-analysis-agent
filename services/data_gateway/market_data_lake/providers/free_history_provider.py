import json
from datetime import date, datetime, time, timezone

from services.data_gateway.market_data_lake.schemas import Asset, RawMarketDataRow


class FreeHistoricalPriceProvider:
    """Fetch daily OHLCV history from free providers and convert to raw rows."""

    def __init__(self) -> None:
        from services.data_gateway.providers.pykrx_provider import PyKRXProvider
        from services.data_gateway.providers.yfinance_provider import YFinanceProvider

        self._pykrx = PyKRXProvider()
        self._yfinance = YFinanceProvider()

    def fetch_history(
        self,
        assets: list[Asset],
        start_date: date,
        end_date: date,
        batch_name: str = "manual_backfill",
    ) -> list[RawMarketDataRow]:
        rows: list[RawMarketDataRow] = []
        for asset in assets:
            rows.extend(self._fetch_asset(asset, start_date, end_date, batch_name))
        return rows

    def _fetch_asset(
        self,
        asset: Asset,
        start_date: date,
        end_date: date,
        batch_name: str,
    ) -> list[RawMarketDataRow]:
        if asset.market == "KR":
            prices = self._pykrx.get_price_history(asset.ticker, "KR", start_date, end_date)
            source = "pykrx"
        else:
            prices = self._yfinance.get_price_history(asset.ticker, "US", start_date, end_date)
            source = "yfinance"

        raw_rows: list[RawMarketDataRow] = []
        fetched_at = datetime.now(timezone.utc)
        for price in prices:
            available_at = datetime.combine(price.date, time(23, 59), tzinfo=timezone.utc)
            fields = {
                "open": price.open,
                "high": price.high,
                "low": price.low,
                "close": price.close,
                "volume": float(price.volume),
            }
            if price.adjusted_close is not None:
                fields["adjusted_close"] = price.adjusted_close
            for field_name, field_value in fields.items():
                raw_rows.append(
                    RawMarketDataRow(
                        asset_id=asset.asset_id,
                        data_date=price.date,
                        field_name=field_name,
                        field_value=float(field_value),
                        source=source,
                        observed_date=price.date,
                        available_at=available_at,
                        fetched_at=fetched_at,
                        batch_name=batch_name,  # type: ignore[arg-type]
                        provider_metadata_json=json.dumps(
                            {"ticker": asset.ticker, "market": asset.market},
                            separators=(",", ":"),
                        ),
                    )
                )
        return raw_rows
