import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const p = await import(`data:text/javascript,${encodeURIComponent(read("../../app/performance/prices.js"))}`);
const json = (name) => JSON.parse(read(`../../app/performance/${name}`));

test("a year shows its own days, the whole period every fifth day and the last", () => {
  const dates = ["2023-12-28", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"];
  assert.deepEqual(p.chartDays(dates, "2024"), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(p.chartDays(dates, "all"), [0, 5, 6]);
});

test("the range surrounds the median and stays empty without a forecast", () => {
  const b = p.bandOf({ median: [null, 100], half: [null, 100] }, [0, 1]);
  assert.equal(b.low[0], null);
  assert.ok(b.low[1] < 100 && b.high[1] > 100);
});

test("every model of the page has price data from the same runs, before the locked period", () => {
  const page = json("performance.json"), actual = json("prices/actual.json");
  assert.deepEqual(actual.runs, page.runs);
  assert.ok(actual.dates.at(-1) < page.locked_from);
  for (const model of new Set(page.views.samsung.flatMap((x) => x.rows.map((r) => r.model)))) {
    const d = json(`prices/${model}.json`);
    for (const x of page.views.samsung) assert.ok(d.metrics[x.id], `${model} ${x.id}`);
    for (const h of Object.values(d.horizons)) assert.equal(h.median.length, actual.dates.length);
  }
});
