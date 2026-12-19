# S0 additive backfill (Task 3 + Task 3a). Reads SUPABASE_DB_URL from the environment / dotenv; no secrets here.
# Every write uses --fill-nulls-only (COALESCE(existing, new)): only NULL cells are filled.
$env:PYTHONPATH = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
$end = (Get-Date).ToString("yyyy-MM-dd")

& $py scripts\s0_backfill_check.py before > .superpowers\sdd\2026-12-19-s0-data-and-p0-baselines\backfill_before.json

# 1) yfinance (scopes cover the brief's list; they also touch other yfinance columns of the same scope)
# Task 3a: AMD and the ETFs (SOXX, SMH, SOXL, SPY, QQQ) are in the us_stocks scope.
foreach ($scope in "kr_stocks","us_stocks","indexes","fx","commodities","rates") {
    & $py -m pipelines.backfill_wide_market_data --start 2000-01-01 --end $end --scope $scope --provider yfinance --fill-nulls-only
}
# 2) pykrx investor flows (kr_stocks scope)
& $py -m pipelines.backfill_wide_market_data --start 2000-01-01 --end $end --scope kr_stocks --provider pykrx --fill-nulls-only
# 3) US Treasury par yield CSV: 2Y, 10Y and derived spread (spread from stored values)
#    (Task 3 used FRED here; it answered 403 and was replaced in Task 3a.)
& $py -m pipelines.backfill_wide_market_data --start 2000-01-01 --end $end --scope rates --provider treasury --fill-nulls-only

& $py scripts\s0_backfill_check.py after > .superpowers\sdd\2026-12-19-s0-data-and-p0-baselines\backfill_after.json
