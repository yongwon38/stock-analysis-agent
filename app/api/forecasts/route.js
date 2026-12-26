import { json, query } from "../db";
import { orEmpty, RULE_VERSION, SYMBOL, VERSION } from "../forecastTables";

export const dynamic = "force-dynamic";

/** The two latest forecast days, the model behind them, the last run and recent closes. ``?page=stock``: R0 of RA-TCHIN. */
export async function GET(request) {
  const version = new URL(request.url).searchParams.get("page") === "stock" ? RULE_VERSION : VERSION;
  const [days, runs, prices] = await Promise.all([
    orEmpty(query(
      `select f.version, m.name, m.status, m.fitted_until::text, f.as_of_date::text, f.horizon, f.base_price, f.prob_up,
              f.price_median, f.price_low, f.price_high, f.opinion, f.created_at::text
       from forecasts f join model_versions m on m.version = f.version
       where f.symbol = $1 and f.version = $2 and f.as_of_date in
         (select distinct as_of_date from forecasts where symbol = $1 and version = $2 order by as_of_date desc limit 2)
       order by f.as_of_date desc, f.horizon`, [SYMBOL, version])),
    orEmpty(query(
      `select as_of_date::text, status, reason, scored, finished_at::text from forecast_runs
       where symbol = $1 and version = $2 order by run_id desc limit 1`, [SYMBOL, version])),
    query(
      `select trade_date::text as date, kr_005930_close as close from market_data_daily_wide
       where kr_005930_close is not null and kr_005930_volume > 0 order by trade_date desc limit 120`)
  ]);
  const asOf = days[0]?.as_of_date;
  return json({
    latest: days.filter((r) => r.as_of_date === asOf),
    previous: days.filter((r) => r.as_of_date !== asOf),
    run: runs[0] || null,
    prices: prices.reverse().map((p) => ({ date: p.date, close: Number(p.close) }))
  });
}
