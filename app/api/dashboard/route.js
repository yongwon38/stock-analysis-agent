import { json, query } from "../db";

export const dynamic = "force-dynamic";

export async function GET() {
  const [
    totals,
    markets,
    sources,
    latestDates,
    recentRuns,
    tableSize,
    quality
  ] = await Promise.all([
    query(`
      select
        (select count(distinct asset_id)::int from market_data_column_map where asset_id is not null) as asset_count,
        (select count(*)::int from market_data_daily_wide) as raw_row_count,
        (select count(*)::int from market_data_column_map where is_active = 1) as raw_asset_count,
        (select min(trade_date)::text from market_data_daily_wide) as first_data_date,
        (select max(trade_date)::text from market_data_daily_wide) as last_data_date
    `),
    query(`
      select coalesce(market, 'GLOBAL') as market, count(distinct asset_id)::int as asset_count
      from market_data_column_map
      where asset_id is not null
      group by coalesce(market, 'GLOBAL')
      order by market
    `),
    query(`
      select primary_provider as source, count(*)::int as row_count
      from market_data_column_map
      group by primary_provider
      order by source
    `),
    query(`
      select
        asset_id,
        max(ticker) as ticker,
        max(display_name_en) as name,
        max(market) as market,
        (select max(trade_date)::text from market_data_daily_wide) as latest_data_date,
        count(*)::int as row_count
      from market_data_column_map
      where asset_id is not null
      group by asset_id
      order by max(market), asset_id
    `),
    query(`
      select run_id, 'wide_market_data' as pipeline_name, scope as batch_name,
             end_date::text as run_date, status, point_count as row_count, message, finished_at::text
      from market_data_ingestion_runs
      order by started_at desc
      limit 8
    `),
    query(`select pg_size_pretty(pg_total_relation_size('market_data_daily_wide')) as raw_table_size`),
    query(`
      select reason as status, count(*)::int as check_count
      from market_data_missing
      group by reason
      order by reason
    `)
  ]);

  return json({
    totals: totals[0],
    markets,
    sources,
    assets: latestDates,
    recentRuns,
    tableSize: tableSize[0],
    quality
  });
}
