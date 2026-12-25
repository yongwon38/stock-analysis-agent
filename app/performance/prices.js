// Which points the price chart draws. No metric is computed here.

export function chartDays(dates, period) {
  const all = dates.map((_, i) => i);
  if (period !== "all") return all.filter((i) => dates[i].startsWith(period));
  return all.filter((i) => i % 5 === 0 || i === dates.length - 1);
}

export const pick = (values, days) => days.map((i) => values[i]);

/** 10% to 90% range: the median times exp(-+ half), half saved in thousandths of log price. */
export function bandOf({ median, half }, days) {
  const edge = (sign) => days.map((i) => (median[i] === null || half[i] === null ? null : median[i] * Math.exp((sign * half[i]) / 1000)));
  return { low: edge(-1), high: edge(1) };
}
