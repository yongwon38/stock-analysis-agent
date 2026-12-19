# S0 backfill run log (Task 3)

Run date: 2026-12-19/20. Table: Supabase `market_data_daily_wide`. All writes used `--fill-nulls-only`
(`COALESCE(existing, new)`), range 2000-01-01 to run date. Commands: `scripts/s0_backfill.ps1`.
Checks: `scripts/s0_backfill_check.py` (SELECT only).

Table rows: before 5347 (2006-01-02..2026-07-02), after 7034 (2000-01-03..2026-12-19).

## Existing-value integrity (Step 3)
200 random existing non-null (date, column) cells, sampled before the run (seed 20261219), compared exactly after:
**compared 200, changed 0.** The same check was also run after the kr_stocks/us_stocks and after the full yfinance
stage, 0 changed each time.

## Run results
| order | provider | scope | result |
|---|---|---|---|
| 1 | yfinance | kr_stocks | success, 153313 points, 30 missing (pykrx-only flow columns, expected) |
| 2 | yfinance | us_stocks | success, 157032 points |
| 3 | yfinance | indexes | success, 47005 points |
| 4 | yfinance | fx | success, 31754 points |
| 5 | yfinance | commodities | success, 31253 points |
| 6 | yfinance | rates | first process hit the 30-minute background limit (killed, fill-nulls makes rerun safe); rerun success, 13552 points, 8 missing (^IRX/derived/KR rate columns with no yfinance source) |
| 7 | pykrx | kr_stocks | **failed**, 0 points, 53 missing (provider_empty). Retried once: same. |
| 8 | fred | rates | **failed**, 0 points, 1 missing: `403 Forbidden` from `fredgraph.csv?id=DGS2`. Retried once: same. |

Not run: `risk` scope, `sentiment`, `kis_night_futures` (out of scope / not in brief).

## Per-column before/after (target columns of the brief)
Columns: before non-null | after non-null | filled | before first..last | after first..last.

| column | before | after | filled | before range | after range |
|---|---|---|---|---|---|
| kr_005930_open | new | 6739 | 6739 | - | 2000-01-04..2026-12-18 |
| kr_005930_high | new | 6739 | 6739 | - | 2000-01-04..2026-12-18 |
| kr_005930_low | new | 6739 | 6739 | - | 2000-01-04..2026-12-18 |
| kr_005930_close | 5065 | 6744 | 1679 | 2006-01-02..2026-07-01 | 2000-01-04..2026-12-18 |
| kr_005930_volume | 5066 | 6744 | 1678 | 2006-01-02..2026-07-02 | 2000-01-04..2026-12-18 |
| kr_000660_close | 5065 | 6744 | 1679 | 2006-01-02..2026-07-01 | 2000-01-04..2026-12-18 |
| kr_000660_volume | 5066 | 6744 | 1678 | 2006-01-02..2026-07-02 | 2000-01-04..2026-12-18 |
| us_nvda_close / volume | 5156 | 6782 | 1626 each | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| us_tsm_close / volume | 5156 | 6782 | 1626 each | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| us_asml_close / volume | 5156 | 6782 | 1626 each | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| us_aapl_close / volume | 5156 | 6782 | 1626 each | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| us_mu_close / volume | new | 6782 | 6782 each | - | 2000-01-03..2026-12-18 |
| index_kospi_close | 5048 | 6640 | 1592 | 2006-01-02..2026-07-01 | 2000-01-04..2026-12-18 |
| index_kosdaq_close | 5048 | 6451 | 1403 | 2006-01-02..2026-07-01 | 2000-10-16..2026-12-18 |
| index_kospi200_close | 5001 | 5002 | 1 | 2006-01-02..2026-06-26 | 2006-01-02..2026-12-18 |
| index_sp500_close | 5156 | 6782 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| index_nasdaq100_close | 5156 | 6782 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| index_dow_close | 5156 | 6782 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| index_sox_close | 5156 | 6782 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| index_vix_close | 5157 | 6785 | 1628 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| fx_usd_krw_close | 5316 | 5981 | 665 | 2006-01-02..2026-07-02 | 2003-12-01..2026-12-19 |
| fx_dxy_close | new | 6811 | 6811 | - | 2000-01-03..2026-12-18 |
| fx_jpy_krw_close | 5315 | 5979 | 664 | 2006-01-02..2026-07-02 | 2003-12-01..2026-12-18 |
| fx_usd_jpy_close | 5318 | 7002 | 1684 | 2006-01-02..2026-07-02 | 2000-01-03..2026-12-18 |
| fx_eur_usd_close | 5317 | 5982 | 665 | 2006-01-02..2026-07-02 | 2003-12-01..2026-12-19 |
| fx_cny_krw_close | 2 | 3 | 1 | 2026-06-28..2026-07-02 | 2026-06-28..2026-12-19 |
| commodity_wti_close | 5156 | 6610 | 1454 | 2006-01-03..2026-07-02 | 2000-08-23..2026-12-18 |
| commodity_brent_close | 4710 | 4828 | 118 | 2007-07-30..2026-07-02 | 2007-07-30..2026-12-18 |
| commodity_gold_close | 5155 | 6602 | 1447 | 2006-01-03..2026-07-02 | 2000-08-30..2026-12-18 |
| commodity_copper_close | 5158 | 6606 | 1448 | 2006-01-03..2026-07-02 | 2000-08-30..2026-12-18 |
| commodity_natural_gas_close | 5157 | 6607 | 1450 | 2006-01-03..2026-07-02 | 2000-08-30..2026-12-18 |
| rate_us_10y | 5150 | 6776 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| rate_us_30y | 5150 | 6776 | 1626 | 2006-01-03..2026-07-02 | 2000-01-03..2026-12-18 |
| kr_005930/kr_000660 foreign/institution/pension_net_buy (6 columns) | 0 | 0 | 0 | - | - |
| rate_us_2y_fred | new | 0 | 0 | - | - |
| rate_us_2y_10y_spread_fred | new | 0 | 0 | - | - |

Notes: first dates are source limits (Yahoo has no USD/KRW, JPY/KRW, EUR/USD before 2003-12-01; no
CNYKRW history, only 3 points; ^KS200 added just 1 cell). Weekend rows exist for fx (e.g. 2026-12-19).

## Step 4: columns that received nothing from the source (exclude from T5 feature list, decide before experiments)
- `kr_005930_{foreign,institution,pension}_net_buy`, `kr_000660_{foreign,institution,pension}_net_buy`:
  pykrx `get_market_trading_value_by_date` returns an empty DataFrame for every date tested (2020-06 and 2026-06),
  while `get_market_ohlcv_by_date` works. So investor-flow history is unavailable from pykrx now; "actual first date" = none.
  Same for the other 8 KR stocks' flow columns (not in brief).
- `rate_us_2y_fred`, `rate_us_2y_10y_spread_fred`: FRED CSV endpoint answered 403 Forbidden from this machine
  (not worked around; the spread derives from 2Y so it is also empty). Needs a decision (e.g. FRED API key path).
- Pre-existing empty, not in the brief and untouched: rate_us_2y (^IRX fallback), rate_us_2y_10y_spread, rate_kr_*,
  sentiment_fear_greed_index, risk_*_volatility_20d, futures_kospi200_night_* (kis_night_futures out of scope).

## Extra-column fills (beyond the brief's list, same scopes, additive NULL fills only)
- KR stock close and volume for 8 other stocks: kr_035420, kr_005380, kr_017670, kr_000270, kr_012330, kr_035720,
  kr_030200, kr_032640 (about 944..1679 cells each column; naver from 2002-10-29, kakao from 2000-02-11, LG U+ from 2000-04-24).
- US stock close and volume: us_googl (464), us_meta (118), us_amzn (1626), us_tm (1626), us_tsla (118), us_gm (118),
  us_vz (1626), us_t (1626).
- `risk_vix_close` was not touched (risk scope not run).

## Task 3a additive run (2026-12-20): AMD, ETFs, Treasury rates
Commands: `--scope us_stocks --provider yfinance --fill-nulls-only` (232312 points, 0 missing), then
`--scope rates --provider treasury --fill-nulls-only` (20232 points, 0 missing), both 2000-01-01..2026-12-20.
FRED was replaced by the official US Treasury Daily Par Yield Curve CSV (FRED returned 403). Catalog `*_fred`
columns removed; the empty DB columns `rate_us_2y_fred`, `rate_us_2y_10y_spread_fred` were not dropped.
Spread = stored `rate_us_10y_ust` - `rate_us_2y_ust`, same-date pairs only, no ffill.

Before/after sample (200 existing non-null cells, drawn across the touchable columns): compared 200, **changed 0**.

| column | filled | first..last |
|---|---|---|
| us_amd_close / volume | 6782 each | 2000-01-03..2026-12-18 |
| us_soxx_close / volume | 6397 each | 2001-07-13..2026-12-18 |
| us_smh_close / volume | 6676 each | 2000-06-05..2026-12-18 |
| us_soxl_close / volume | 4221 each | 2010-03-11..2026-12-18 |
| us_spy_close / volume | 6782 each | 2000-01-03..2026-12-18 |
| us_qqq_close / volume | 6782 each | 2000-01-03..2026-12-18 |
| rate_us_2y_ust | 6744 | 2000-01-03..2026-12-18 |
| rate_us_10y_ust | 6744 | 2000-01-03..2026-12-18 |
| rate_us_2y_10y_spread_ust | 6744 | 2000-01-03..2026-12-18 |

Extra-column fills in scope: none (all other columns' non-null counts unchanged). Source limits: SOXX starts
2001-07-13, SMH 2000-06-05, SOXL 2010-03-11 (fund inception). Nothing else was unavailable in this run.
