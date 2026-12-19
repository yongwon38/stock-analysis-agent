from datetime import date, datetime

from services.data_gateway.market_data_lake.schemas import DataQualityCheck, RawMarketDataRow


def validate_raw_rows(
    rows: list[RawMarketDataRow],
    run_id: str,
    as_of_date: date,
) -> list[DataQualityCheck]:
    checks: list[DataQualityCheck] = []
    if not rows:
        return [
            DataQualityCheck(
                run_id=run_id,
                check_name="raw_rows_present",
                as_of_date=as_of_date,
                status="fail",
                severity="critical",
                message="No raw market data rows were produced.",
            )
        ]

    checks.append(
        DataQualityCheck(
            run_id=run_id,
            check_name="raw_rows_present",
            as_of_date=as_of_date,
            status="pass",
            severity="info",
            message=f"{len(rows)} raw rows produced.",
        )
    )

    duplicate_keys = _duplicate_keys(rows)
    checks.append(
        DataQualityCheck(
            run_id=run_id,
            check_name="raw_unique_key_duplicates",
            as_of_date=as_of_date,
            status="fail" if duplicate_keys else "pass",
            severity="critical" if duplicate_keys else "info",
            message=f"{len(duplicate_keys)} duplicate raw keys found.",
        )
    )

    missing_required = [
        r.asset_id
        for r in rows
        if not all(
            [
                r.source,
                r.data_date,
                r.observed_date,
                r.available_at,
                r.fetched_at,
                r.batch_name,
            ]
        )
    ]
    checks.append(
        DataQualityCheck(
            run_id=run_id,
            check_name="raw_required_metadata",
            as_of_date=as_of_date,
            status="fail" if missing_required else "pass",
            severity="critical" if missing_required else "info",
            message=f"{len(missing_required)} rows missing required metadata.",
        )
    )

    time_errors = [
        r.asset_id
        for r in rows
        if _as_naive_utc(r.available_at) > _as_naive_utc(r.fetched_at)
    ]
    checks.append(
        DataQualityCheck(
            run_id=run_id,
            check_name="available_at_not_after_fetched_at",
            as_of_date=as_of_date,
            status="fail" if time_errors else "pass",
            severity="critical" if time_errors else "info",
            message=f"{len(time_errors)} rows have available_at after fetched_at.",
        )
    )
    return checks


def _duplicate_keys(rows: list[RawMarketDataRow]) -> set[tuple[str, date, str, str]]:
    seen: set[tuple[str, date, str, str]] = set()
    duplicates: set[tuple[str, date, str, str]] = set()
    for row in rows:
        key = (row.asset_id, row.data_date, row.field_name, row.source)
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return duplicates


def _as_naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone().replace(tzinfo=None)

