import { json, query } from "../db";
import { orEmpty, RULE_VERSION, SYMBOL, VERSION } from "../forecastTables";

export const dynamic = "force-dynamic";
const DAYS = 60;

/** Saved forecasts with their outcomes, and the summary the daily job computed (nothing is recomputed here). */
export async function GET() {
  const [rows, runs, rule] = await Promise.all([
    orEmpty(query(
      `select f.as_of_date::text, f.horizon, f.base_price, f.prob_up, f.price_low, f.price_high, f.opinion, f.version,
              o.target_date::text, o.realized_return, (o.forecast_id is not null) as scored
       from forecasts f left join forecast_outcomes o on o.forecast_id = f.id
       where f.symbol = $1 and f.version = $2 and f.as_of_date in
         (select distinct as_of_date from forecasts where symbol = $1 and version = $2 order by as_of_date desc limit ${DAYS})
       order by f.as_of_date desc, f.horizon`, [SYMBOL, VERSION])),
    orEmpty(query(
      `select summary, finished_at::text from forecast_runs
       where symbol = $1 and version = $2 and summary is not null order by run_id desc limit 1`, [SYMBOL, VERSION])),
    orEmpty(query(
      `select summary->'position' as position, summary->'money' as money, summary->'signals' as signals, summary->'min_scored' as min_scored
       from forecast_runs where symbol = $1 and version = $2 and summary is not null order by run_id desc limit 1`, [SYMBOL, RULE_VERSION]))
  ]);
  return json({
    rows, summary: runs[0]?.summary || null, summaryAt: runs[0]?.finished_at || null,
    trading: rule[0]?.position ? { version: RULE_VERSION, ...rule[0] } : null
  });
}
