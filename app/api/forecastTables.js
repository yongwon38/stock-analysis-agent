export const SYMBOL = "005930";
/** The one model shown on the pages (configs/serving.yaml). Other versions are recorded but not mixed in. */
export const VERSION = "garch_t_v1";
/** The model behind the virtual trading record (configs/serving_r0.yaml). Only its run summary is read. */
export const RULE_VERSION = "r0_v1";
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
