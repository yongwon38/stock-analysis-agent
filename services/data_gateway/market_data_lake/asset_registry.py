from collections.abc import Iterable

from services.data_gateway.market_data_lake.database import DatabaseManager
from services.data_gateway.market_data_lake.schemas import Asset


class AssetRegistry:
    def __init__(self, assets: Iterable[Asset] | None = None) -> None:
        self._assets = list(assets or default_assets())

    @property
    def assets(self) -> list[Asset]:
        return list(self._assets)

    def initialize(self, db: DatabaseManager) -> int:
        return db.upsert_assets(self._assets)

    def active_for_batch(self, batch_name: str) -> list[Asset]:
        active = [a for a in self._assets if a.is_active]
        if batch_name == "morning":
            return [a for a in active if a.market in {"US", "GLOBAL", "MACRO"}]
        if batch_name == "afternoon":
            return [a for a in active if a.market == "KR"]
        raise ValueError(f"Unsupported batch_name: {batch_name}")

    def by_asset_id(self, asset_id: str) -> Asset:
        for asset in self._assets:
            if asset.asset_id == asset_id:
                return asset
        raise KeyError(asset_id)


def default_assets() -> list[Asset]:
    return [
        Asset(asset_id="KR_005930", ticker="005930", name="Samsung Electronics", market="KR", asset_type="stock", currency="KRW", sector="semiconductors"),
        Asset(asset_id="KR_000660", ticker="000660", name="SK Hynix", market="KR", asset_type="stock", currency="KRW", sector="semiconductors"),
        Asset(asset_id="KR_035420", ticker="035420", name="NAVER", market="KR", asset_type="stock", currency="KRW", sector="internet"),
        Asset(asset_id="KR_005380", ticker="005380", name="Hyundai Motor", market="KR", asset_type="stock", currency="KRW", sector="autos"),
        Asset(asset_id="KR_017670", ticker="017670", name="SK Telecom", market="KR", asset_type="stock", currency="KRW", sector="telecom"),
        Asset(asset_id="KR_000270", ticker="000270", name="Kia", market="KR", asset_type="stock", currency="KRW", sector="autos"),
        Asset(asset_id="KR_012330", ticker="012330", name="Hyundai Mobis", market="KR", asset_type="stock", currency="KRW", sector="autos"),
        Asset(asset_id="KR_035720", ticker="035720", name="Kakao", market="KR", asset_type="stock", currency="KRW", sector="internet"),
        Asset(asset_id="KR_030200", ticker="030200", name="KT", market="KR", asset_type="stock", currency="KRW", sector="telecom"),
        Asset(asset_id="KR_032640", ticker="032640", name="LG Uplus", market="KR", asset_type="stock", currency="KRW", sector="telecom"),
        Asset(asset_id="US_NVDA", ticker="NVDA", name="NVIDIA", market="US", asset_type="stock", currency="USD", sector="semiconductors"),
        Asset(asset_id="US_TSM", ticker="TSM", name="TSMC", market="US", asset_type="stock", currency="USD", sector="semiconductors"),
        Asset(asset_id="US_ASML", ticker="ASML", name="ASML", market="US", asset_type="stock", currency="USD", sector="semiconductor_equipment"),
        Asset(asset_id="US_AAPL", ticker="AAPL", name="Apple", market="US", asset_type="stock", currency="USD", sector="technology"),
        Asset(asset_id="US_GOOGL", ticker="GOOGL", name="Alphabet", market="US", asset_type="stock", currency="USD", sector="technology"),
        Asset(asset_id="US_META", ticker="META", name="Meta Platforms", market="US", asset_type="stock", currency="USD", sector="technology"),
        Asset(asset_id="US_AMZN", ticker="AMZN", name="Amazon", market="US", asset_type="stock", currency="USD", sector="technology"),
        Asset(asset_id="US_TM", ticker="TM", name="Toyota", market="US", asset_type="stock", currency="USD", sector="autos"),
        Asset(asset_id="US_TSLA", ticker="TSLA", name="Tesla", market="US", asset_type="stock", currency="USD", sector="autos"),
        Asset(asset_id="US_GM", ticker="GM", name="General Motors", market="US", asset_type="stock", currency="USD", sector="autos"),
        Asset(asset_id="US_VZ", ticker="VZ", name="Verizon", market="US", asset_type="stock", currency="USD", sector="telecom"),
        Asset(asset_id="US_T", ticker="T", name="AT&T", market="US", asset_type="stock", currency="USD", sector="telecom"),
        Asset(asset_id="GLOBAL_SPX", ticker="^GSPC", name="S&P 500", market="GLOBAL", asset_type="index", currency="USD"),
        Asset(asset_id="GLOBAL_NDX", ticker="^NDX", name="Nasdaq 100", market="GLOBAL", asset_type="index", currency="USD"),
        Asset(asset_id="MACRO_VIX", ticker="^VIX", name="VIX", market="MACRO", asset_type="index", currency="USD"),
        Asset(asset_id="MACRO_USDKRW", ticker="KRW=X", name="USD/KRW", market="MACRO", asset_type="fx", currency="KRW"),
    ]
