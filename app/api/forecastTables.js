export const SYMBOL = "005930";
/** The one model shown on the pages: R0, a linear baseline and not a CHIN (configs/serving_r0.yaml, user decision 2026-12-26). GARCH-t is recorded but not shown. */
export const VERSION = "r0_v1";
const MISSING_TABLE = "42P01";

/** Before the first daily run the forecast tables may not exist: that is "no forecasts yet", not an error. */
export async function orEmpty(rows) {
  try {
    return await rows;
  } catch (error) {
    if (error.code === MISSING_TABLE) return [];
    throw error;
  }
}
