from services.data_gateway.market_data_lake.asset_registry import AssetRegistry


def test_asset_registry_splits_assets_by_batch():
    registry = AssetRegistry()

    morning = registry.active_for_batch("morning")
    afternoon = registry.active_for_batch("afternoon")

    assert morning
    assert afternoon
    assert all(asset.market in {"US", "GLOBAL", "MACRO"} for asset in morning)
    assert all(asset.market == "KR" for asset in afternoon)


def test_asset_registry_maps_asset_id():
    registry = AssetRegistry()

    asset = registry.by_asset_id("US_NVDA")

    assert asset.ticker == "NVDA"
    assert asset.market == "US"

