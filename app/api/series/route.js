import { json, query } from "../db";

export const dynamic = "force-dynamic";

const FIELD_ALLOWLIST = new Set([
  "close",
  "volume",
  "foreign_net_buy",
  "institution_net_buy",
  "pension_net_buy",
  "yield",
  "spread",
  "value",
  "volatility_20d"
]);

export async function GET(request) {
  const { searchParams } = new URL(request.url);
  const assetId = searchParams.get("assetId") || "US_NVDA";
  const field = searchParams.get("field") || "close";
  const limit = Math.min(Number(searchParams.get("limit") || 260), 1000);

  if (!FIELD_ALLOWLIST.has(field)) {
    return json({ error: "Unsupported field" }, { status: 400 });
  }

  const columnRows = await query(
    `
    select column_name
    from market_data_column_map
    where asset_id = $1 and field_name = $2 and is_active = 1
    limit 1
    `,
    [assetId, field]
  );

  if (!columnRows.length) {
    return json({ error: "No mapped column for asset and field" }, { status: 404 });
  }

  const columnName = columnRows[0].column_name;
  if (!/^[a-z][a-z0-9_]*$/.test(columnName)) {
    return json({ error: "Unsafe mapped column" }, { status: 500 });
  }

  const rows = await query(
    `
    select trade_date::text as data_date, ${columnName} as field_value
    from market_data_daily_wide
    where ${columnName} is not null
    order by trade_date desc
    limit $1
    `,
    [limit]
  );

  return json({
    assetId,
    field,
    columnName,
    points: rows.reverse().map((row) => ({
      date: row.data_date,
      value: Number(row.field_value)
    }))
  });
}
