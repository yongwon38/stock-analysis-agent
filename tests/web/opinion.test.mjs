import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const load = async (path) => import(`data:text/javascript,${encodeURIComponent(readFileSync(new URL(path, import.meta.url), "utf8"))}`);
const o = await load("../../app/opinion.js");
const { forecastRun } = await load("../../app/status/summary.js");

const row = (x = {}) => ({ horizon: 1, version: "v1", as_of_date: "2026-12-24", prob_up: 0.503, opinion: "neutral", base_price: 100, price_low: 95, price_high: 105, scored: true, realized_return: 0.01, ...x });

test("headline says the stored opinion and warns when the forecast is old", () => {
  assert.match(o.headline([row()], new Date("2026-12-27T12:00:00+09:00")).title, /방향이 뚜렷하지 않아요/);
  assert.match(o.headline([row({ opinion: "up" })], new Date("2026-12-25T12:00:00+09:00")).title, /오를 가능성이 더 커요/);
  assert.equal(o.headline([row()], new Date("2027-01-05T12:00:00+09:00")).title, "새 예측이 늦어지고 있어요");
  assert.equal(o.headline([], new Date()), null);
});

test("change compares the same model only", () => {
  const before = row({ prob_up: 0.49, as_of_date: "2026-12-23" });
  assert.equal(o.change([row()], [before]).text, "+1.3%p");
  assert.equal(o.change([row({ prob_up: 0.48 })], [before]).text, "−1.0%p");
  assert.equal(o.change([row()], [{ ...before, version: "v2" }]), null);
  assert.equal(o.change([row()], []), null);
});

test("ratios and R² stay hidden below the minimum", () => {
  const s = { n: 19, up_calls: 10, up_hits: 6, down_calls: 0, down_hits: 0, actual_up: 9, actual_down: 10, in_range: 15 };
  const text = (x) => JSON.stringify(o.scores(x, 20));
  assert.ok(!text(s).includes("60%") && text(s).includes("10번 중 6번") && text(s).includes("20번부터"));
  assert.ok(text({ ...s, n: 20, r2: 0.0123 }).includes("60% (10번 중 6번)"));
  assert.ok(text({ ...s, n: 20, r2: 0.0123 }).includes("1.23%"));
  assert.equal(o.scores(undefined, 20)[0].value, "아직 없음");
});

test("outcomes: opinions are right or wrong, unclear ones only in or out of range", () => {
  assert.equal(o.outcome(row({ scored: false })).text, "결과를 기다리는 중");
  assert.equal(o.outcome(row({ realized_return: null })).tone, "muted");
  assert.equal(o.outcome(row()).verdict, "범위 안");
  assert.equal(o.outcome(row({ realized_return: 0.1 })).verdict, "범위 밖");
  assert.equal(o.outcome(row({ opinion: "down" })).verdict, "틀림");
  assert.equal(o.outcome(row({ opinion: "down", realized_return: -0.01 })).verdict, "맞음");
});

test("status shows the reason of a refused run", () => {
  const [save] = forecastRun({ status: "refused", reason: "자료가 아직 없어요.", scored: 0, finished_at: "2026-12-25 01:00:00+09" });
  assert.deepEqual([save.value, save.note, save.tone], ["저장하지 않음", "자료가 아직 없어요.", "warn"]);
  assert.equal(forecastRun(null)[0].value, "시작 전");
});
