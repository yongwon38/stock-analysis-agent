import json
from datetime import date, datetime, time, timezone

from services.data_gateway.market_data_lake.providers.base import BaseMarketDataProvider
from services.data_gateway.market_data_lake.schemas import Asset, RawMarketDataRow


class MockMarketDataProvider(BaseMarketDataProvider):
    """Deterministic no-network market data for tests and local MVP runs."""

    @property
    def source_name(self) -> str:
        return "mock"

    def fetch(self, assets: list[Asset], run_date: date, batch_name: str) -> list[RawMarketDataRow]:
        if batch_name not in {"morning", "afternoon"}:
            raise ValueError(f"Unsupported batch_name: {batch_name}")

        fetched_at = datetime.combine(run_date, time(8, 0), tzinfo=timezone.utc)
        if batch_name == "afternoon":
            fetched_at = datetime.combine(run_date, time(8, 0), tzinfo=timezone.utc)

        rows: list[RawMarketDataRow] = []
        for index, asset in enumerate(assets, start=1):
            rows.extend(self._rows_for_asset(asset, run_date, batch_name, fetched_at, index))
        return rows

    def _rows_for_asset(
        self,
        asset: Asset,
        run_date: date,
        batch_name: str,
        fetched_at: datetime,
        index: int,
    ) -> list[RawMarketDataRow]:
        base = 100.0 + index * 10
        fields = {
            "open": base,
            "high": base * 1.02,
            "low": base * 0.98,
            "close": base * 1.01,
            "volume": 1_000_000.0 + index * 1_000.0,
        }
        if asset.market == "KR":
            fields.update(
                {
                    "trading_value": fields["close"] * fields["volume"],
                    "foreign_net_buy": 10_000.0 + index,
                    "institution_net_buy": -5_000.0 - index,
                    "pension_net_buy": 1_000.0 + index,
                }
            )
        if asset.market in {"US", "GLOBAL"}:
            fields["adjusted_close"] = fields["close"]
        if asset.market == "MACRO":
            fields = {"close": base, "value": base}

        return [
            RawMarketDataRow(
                asset_id=asset.asset_id,
                data_date=run_date,
                field_name=name,
                field_value=round(value, 6),
                source=self.source_name,
                observed_date=run_date,
                available_at=fetched_at,
                fetched_at=fetched_at,
                batch_name=batch_name,  # type: ignore[arg-type]
                provider_metadata_json=json.dumps(
                    {"ticker": asset.ticker, "market": asset.market},
                    separators=(",", ":"),
                ),
            )
            for name, value in fields.items()
        ]

