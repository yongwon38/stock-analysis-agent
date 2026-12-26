export const SYMBOL = "005930";
/** The model of the today and record pages (configs/serving.yaml). One page section never mixes versions. */
export const VERSION = "garch_t_v1";
/** R0 of RA-TCHIN (configs/serving_r0.yaml): the virtual trading record, and the stock page (user decision 2026-12-26). */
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
