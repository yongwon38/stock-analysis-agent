export const SYMBOL = "005930";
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
