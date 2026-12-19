from services.data_gateway.market_data_lake.daily_market_schemas import MarketDataColumn


KR_STOCKS = [
    ("KR_005930", "005930", "삼성전자", "Samsung Electronics"),
    ("KR_000660", "000660", "SK하이닉스", "SK Hynix"),
    ("KR_035420", "035420", "NAVER", "NAVER"),
    ("KR_005380", "005380", "현대차", "Hyundai Motor"),
    ("KR_017670", "017670", "SK텔레콤", "SK Telecom"),
    ("KR_000270", "000270", "기아", "Kia"),
    ("KR_012330", "012330", "현대모비스", "Hyundai Mobis"),
    ("KR_035720", "035720", "카카오", "Kakao"),
    ("KR_030200", "030200", "KT", "KT"),
    ("KR_032640", "032640", "LG유플러스", "LG Uplus"),
]

US_STOCKS = [
    ("US_NVDA", "NVDA", "NVIDIA", "NVIDIA"),
    ("US_TSM", "TSM", "TSMC", "TSMC"),
    ("US_ASML", "ASML", "ASML", "ASML"),
    ("US_AAPL", "AAPL", "Apple", "Apple"),
    ("US_GOOGL", "GOOGL", "Alphabet", "Alphabet"),
    ("US_META", "META", "Meta", "Meta Platforms"),
    ("US_AMZN", "AMZN", "Amazon", "Amazon"),
    ("US_TM", "TM", "Toyota", "Toyota"),
    ("US_TSLA", "TSLA", "Tesla", "Tesla"),
    ("US_GM", "GM", "General Motors", "General Motors"),
    ("US_MU", "MU", "Micron", "Micron Technology"),
    ("US_VZ", "VZ", "Verizon", "Verizon"),
    ("US_T", "T", "AT&T", "AT&T"),
    # SPEC-§1.1 / PAPER-§2.1 source-mandated inputs restored in Task 3a (AMD and ETFs).
    ("US_AMD", "AMD", "AMD", "Advanced Micro Devices"),
    ("US_SOXX", "SOXX", "SOXX ETF", "iShares Semiconductor ETF"),
    ("US_SMH", "SMH", "SMH ETF", "VanEck Semiconductor ETF"),
    ("US_SOXL", "SOXL", "SOXL ETF", "Direxion Daily Semiconductor Bull 3X ETF"),
    ("US_SPY", "SPY", "SPY ETF", "SPDR S&P 500 ETF"),
    ("US_QQQ", "QQQ", "QQQ ETF", "Invesco QQQ ETF"),
]


def market_data_columns() -> list[MarketDataColumn]:
    columns: list[MarketDataColumn] = []
    for asset_id, ticker, name_ko, name_en in KR_STOCKS:
        prefix = f"kr_{ticker.lower()}"
        yahoo_symbol = f"{ticker}.KS"
        columns.extend(
            [
                _column(f"{prefix}_close", f"{name_ko} 종가", f"{name_en} close", "stock_price", asset_id, ticker, "KR", "close", yahoo_symbol, "yfinance"),
                _column(f"{prefix}_volume", f"{name_ko} 거래량", f"{name_en} volume", "stock_price", asset_id, ticker, "KR", "volume", yahoo_symbol, "yfinance"),
                *_kr_ohl(prefix, ticker, name_ko, name_en, asset_id, yahoo_symbol),
                _column(f"{prefix}_foreign_net_buy", f"{name_ko} 외국인 순매수", f"{name_en} foreign net buy", "stock_flow", asset_id, ticker, "KR", "foreign_net_buy", ticker, "pykrx"),
                _column(f"{prefix}_institution_net_buy", f"{name_ko} 기관 순매수", f"{name_en} institution net buy", "stock_flow", asset_id, ticker, "KR", "institution_net_buy", ticker, "pykrx"),
                _column(f"{prefix}_pension_net_buy", f"{name_ko} 연기금 순매수", f"{name_en} pension net buy", "stock_flow", asset_id, ticker, "KR", "pension_net_buy", ticker, "pykrx"),
            ]
        )
    for asset_id, ticker, name_ko, name_en in US_STOCKS:
        prefix = f"us_{ticker.lower()}"
        columns.extend(
            [
                _column(f"{prefix}_close", f"{name_ko} 종가", f"{name_en} close", "stock_price", asset_id, ticker, "US", "close", ticker, "yfinance"),
                _column(f"{prefix}_volume", f"{name_ko} 거래량", f"{name_en} volume", "stock_price", asset_id, ticker, "US", "volume", ticker, "yfinance"),
            ]
        )

    columns.extend(
        [
            _column("index_kospi_close", "코스피 종가", "KOSPI close", "index", "INDEX_KOSPI", "KOSPI", "KR", "close", "^KS11", "yfinance"),
            _column("index_kosdaq_close", "코스닥 종가", "KOSDAQ close", "index", "INDEX_KOSDAQ", "KOSDAQ", "KR", "close", "^KQ11", "yfinance"),
            _column("index_kospi200_close", "코스피200 종가", "KOSPI 200 close", "index", "INDEX_KOSPI200", "KOSPI200", "KR", "close", "^KS200", "yfinance"),
            _column("index_sp500_close", "S&P 500 종가", "S&P 500 close", "index", "INDEX_SP500", "^GSPC", "US", "close", "^GSPC", "yfinance"),
            _column("index_nasdaq100_close", "나스닥100 종가", "Nasdaq 100 close", "index", "INDEX_NASDAQ100", "^NDX", "US", "close", "^NDX", "yfinance"),
            _column("index_dow_close", "다우 종가", "Dow close", "index", "INDEX_DOW", "^DJI", "US", "close", "^DJI", "yfinance"),
            _column("index_sox_close", "필라델피아 반도체 종가", "SOX close", "index", "INDEX_SOX", "^SOX", "US", "close", "^SOX", "yfinance"),
            _column("index_vix_close", "VIX 종가", "VIX close", "index", "INDEX_VIX", "^VIX", "US", "close", "^VIX", "yfinance"),
            _column("futures_kospi200_night_open", "코스피200 야간선물 시가", "KOSPI 200 night futures open", "future", "FUTURES_KOSPI200_NIGHT", "KOSPI200_FRONT", "KR", "open", "KOSPI200_FRONT", "kis_night_futures"),
            _column("futures_kospi200_night_high", "코스피200 야간선물 고가", "KOSPI 200 night futures high", "future", "FUTURES_KOSPI200_NIGHT", "KOSPI200_FRONT", "KR", "high", "KOSPI200_FRONT", "kis_night_futures"),
            _column("futures_kospi200_night_low", "코스피200 야간선물 저가", "KOSPI 200 night futures low", "future", "FUTURES_KOSPI200_NIGHT", "KOSPI200_FRONT", "KR", "low", "KOSPI200_FRONT", "kis_night_futures"),
            _column("futures_kospi200_night_close", "코스피200 야간선물 종가", "KOSPI 200 night futures close", "future", "FUTURES_KOSPI200_NIGHT", "KOSPI200_FRONT", "KR", "close", "KOSPI200_FRONT", "kis_night_futures"),
            _column("futures_kospi200_night_volume", "코스피200 야간선물 거래량", "KOSPI 200 night futures volume", "future", "FUTURES_KOSPI200_NIGHT", "KOSPI200_FRONT", "KR", "volume", "KOSPI200_FRONT", "kis_night_futures"),
            _column("fx_usd_krw_close", "원/달러 환율", "USD/KRW close", "fx", "FX_USD_KRW", "KRW=X", "GLOBAL", "close", "KRW=X", "yfinance"),
            _column("fx_dxy_close", "달러 인덱스", "US Dollar Index close", "fx", "FX_DXY", "DX-Y.NYB", "GLOBAL", "close", "DX-Y.NYB", "yfinance"),
            _column("fx_jpy_krw_close", "원/엔 환율", "JPY/KRW close", "fx", "FX_JPY_KRW", "JPYKRW=X", "GLOBAL", "close", "JPYKRW=X", "yfinance"),
            _column("fx_usd_jpy_close", "달러/엔 환율", "USD/JPY close", "fx", "FX_USD_JPY", "JPY=X", "GLOBAL", "close", "JPY=X", "yfinance"),
            _column("fx_eur_usd_close", "유로/달러 환율", "EUR/USD close", "fx", "FX_EUR_USD", "EURUSD=X", "GLOBAL", "close", "EURUSD=X", "yfinance"),
            _column("fx_cny_krw_close", "원/위안 환율", "CNY/KRW close", "fx", "FX_CNY_KRW", "CNYKRW=X", "GLOBAL", "close", "CNYKRW=X", "yfinance"),
            _column("commodity_wti_close", "WTI 유가", "WTI crude close", "commodity", "COMMODITY_WTI", "CL=F", "GLOBAL", "close", "CL=F", "yfinance"),
            _column("commodity_brent_close", "Brent 유가", "Brent crude close", "commodity", "COMMODITY_BRENT", "BZ=F", "GLOBAL", "close", "BZ=F", "yfinance"),
            _column("commodity_gold_close", "금 가격", "Gold close", "commodity", "COMMODITY_GOLD", "GC=F", "GLOBAL", "close", "GC=F", "yfinance"),
            _column("commodity_copper_close", "구리 가격", "Copper close", "commodity", "COMMODITY_COPPER", "HG=F", "GLOBAL", "close", "HG=F", "yfinance"),
            _column("commodity_natural_gas_close", "천연가스 가격", "Natural gas close", "commodity", "COMMODITY_NATURAL_GAS", "NG=F", "GLOBAL", "close", "NG=F", "yfinance"),
            _column("rate_us_2y", "미국 13주 단기채 금리(^IRX)", "US 13-week T-bill yield (^IRX)", "rate", "RATE_US_2Y", "^IRX", "US", "yield", "^IRX", "fallback"),
            _column("rate_us_2y_ust", "미국채 2년 금리(재무부 Par Yield)", "US 2Y yield (Treasury par yield curve)", "rate", "RATE_US_2Y_UST", "2 Yr", "US", "yield", "2 Yr", "treasury"),
            _column("rate_us_10y_ust", "미국채 10년 금리(재무부 Par Yield)", "US 10Y yield (Treasury par yield curve)", "rate", "RATE_US_10Y_UST", "10 Yr", "US", "yield", "10 Yr", "treasury"),
            _column("rate_us_10y", "미국채 10년 금리", "US 10Y yield", "rate", "RATE_US_10Y", "^TNX", "US", "yield", "^TNX", "yfinance"),
            _column("rate_us_30y", "미국채 30년 금리", "US 30Y yield", "rate", "RATE_US_30Y", "^TYX", "US", "yield", "^TYX", "yfinance"),
            _column("rate_us_2y_10y_spread", "미국 2년-10년 금리차", "US 2Y-10Y spread", "rate", "RATE_US_2Y_10Y_SPREAD", None, "US", "spread", None, "derived"),
            _column("rate_us_2y_10y_spread_ust", "미국 2년-10년 금리차(재무부)", "US 2Y-10Y spread (Treasury)", "rate", "RATE_US_2Y_10Y_SPREAD_UST", None, "US", "spread", None, "derived"),
            _column("rate_kr_3y", "한국 국고채 3년 금리", "KR 3Y yield", "rate", "RATE_KR_3Y", None, "KR", "yield", None, "fallback"),
            _column("rate_kr_5y", "한국 국고채 5년 금리", "KR 5Y yield", "rate", "RATE_KR_5Y", None, "KR", "yield", None, "fallback"),
            _column("rate_kr_10y", "한국 국고채 10년 금리", "KR 10Y yield", "rate", "RATE_KR_10Y", None, "KR", "yield", None, "fallback"),
            _column("rate_kr_3y_10y_spread", "한국 3년-10년 금리차", "KR 3Y-10Y spread", "rate", "RATE_KR_3Y_10Y_SPREAD", None, "KR", "spread", None, "derived"),
            _column("sentiment_fear_greed_index", "공포탐욕지수", "Fear & Greed Index", "sentiment", "SENTIMENT_FEAR_GREED", None, "US", "value", None, "optional"),
            _column("risk_vix_close", "리스크 VIX 종가", "Risk VIX close", "risk", "RISK_VIX", "^VIX", "US", "close", "^VIX", "yfinance"),
            _column("risk_usd_krw_volatility_20d", "원/달러 20일 변동성", "USD/KRW 20D volatility", "risk", "RISK_USD_KRW_VOL_20D", None, "GLOBAL", "volatility_20d", None, "derived"),
            _column("risk_kospi_volatility_20d", "코스피 20일 변동성", "KOSPI 20D volatility", "risk", "RISK_KOSPI_VOL_20D", None, "KR", "volatility_20d", None, "derived"),
            _column("risk_sp500_volatility_20d", "S&P 500 20일 변동성", "S&P 500 20D volatility", "risk", "RISK_SP500_VOL_20D", None, "US", "volatility_20d", None, "derived"),
        ]
    )
    return columns


def _kr_ohl(prefix, ticker, name_ko, name_en, asset_id, yahoo_symbol) -> list[MarketDataColumn]:
    # S0 adds open/high/low for the target asset only.
    if ticker != "005930":
        return []
    return [
        _column(f"{prefix}_open", f"{name_ko} 시가", f"{name_en} open", "stock_price", asset_id, ticker, "KR", "open", yahoo_symbol, "yfinance"),
        _column(f"{prefix}_high", f"{name_ko} 고가", f"{name_en} high", "stock_price", asset_id, ticker, "KR", "high", yahoo_symbol, "yfinance"),
        _column(f"{prefix}_low", f"{name_ko} 저가", f"{name_en} low", "stock_price", asset_id, ticker, "KR", "low", yahoo_symbol, "yfinance"),
    ]


def columns_for_scope(scope: str) -> list[MarketDataColumn]:
    columns = market_data_columns()
    if scope == "all":
        return columns
    category_by_scope = {
        "kr_stocks": {"stock_price", "stock_flow"},
        "us_stocks": {"stock_price"},
        "indexes": {"index"},
        "futures": {"future"},
        "fx": {"fx"},
        "commodities": {"commodity"},
        "rates": {"rate"},
        "sentiment": {"sentiment"},
        "risk": {"risk"},
    }
    allowed = category_by_scope.get(scope)
    if allowed is None:
        raise ValueError(f"Unsupported scope: {scope}")
    if scope == "kr_stocks":
        return [c for c in columns if c.category in allowed and c.market == "KR"]
    if scope == "us_stocks":
        return [c for c in columns if c.category in allowed and c.market == "US"]
    return [c for c in columns if c.category in allowed]


def _column(
    column_name: str,
    display_name_ko: str,
    display_name_en: str,
    category: str,
    asset_id: str | None,
    ticker: str | None,
    market: str | None,
    field_name: str,
    provider_symbol: str | None,
    primary_provider: str,
) -> MarketDataColumn:
    return MarketDataColumn(
        column_name=column_name,
        display_name_ko=display_name_ko,
        display_name_en=display_name_en,
        category=category,  # type: ignore[arg-type]
        asset_id=asset_id,
        ticker=ticker,
        market=market,
        field_name=field_name,
        provider_symbol=provider_symbol,
        primary_provider=primary_provider,
    )
