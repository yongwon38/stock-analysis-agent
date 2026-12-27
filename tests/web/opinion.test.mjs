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

test("virtual trading shows the stored actions and hides ratios below the minimum", () => {
  const t = {
    min_scored: 20, money: null,
    position: { held: true, as_of: "2026-12-29", trades: 1, last_change: "2026-12-28", log: [
      { day: "2026-12-29", forecast: null, action: "keep" }, { day: "2026-12-28", forecast: 0.0041, action: "buy" }] },
    signals: { n: 1, up: 1, up_hits: 1, down: 0, down_hits: 0, actual_up: 1, actual_down: 0 }
  };
  const v = o.trading(t);
  assert.deepEqual(v.log.map((r) => r.value), ["그대로 · 보유 중", "산다"]);
  assert.match(v.log[1].note, /\+0\.41%/);
  assert.equal(v.now[0].value, "보유 중");
  assert.equal(v.now[2].value, "1번 중 1번");
  assert.deepEqual([v.money, v.period], [[], null]);
  const m = { from: "2026-12-28", to: "2027-02-01", model: 11000000, hold: 10500000, model_cost: 10900000, hold_cost: 10480000 };
  const full = o.trading({ ...t, money: m, signals: { ...t.signals, n: 20 } });
  assert.equal(full.money[0].value, "10,900,000원");
  assert.equal(full.now[2].value, "100% (1번 중 1번)");
});

test("trade-day precision shows counts first and ratios from the minimum on", () => {
  assert.deepEqual(o.tradePrecision(null).rows.map((r) => r.value), ["아직 없음", "아직 없음"]);
  const log = [{ kind: "sell", day: "2027-02-01", until: "2027-02-09", result: -0.012 }, { kind: "buy", day: "2027-01-04", until: "2027-02-01", result: 0.034 }];
  const t = { min_scored: 20, round_trips: { buys: 3, buy_wins: 2, sells: 2, sell_wins: 1, log } };
  const v = o.tradePrecision(t);
  assert.deepEqual(v.rows.map((r) => r.value), ["3번 중 2번", "2번 중 1번"]);
  assert.match(v.rows[0].note, /과거 시험 59%, 아무 때나 했다면 5[01]%/);
  assert.deepEqual(v.log.map((r) => r.value), ["−1.20% · 실패", "+3.40% · 성공"]);
  assert.match(v.log[0].label, /2027년 2월 1일 매도 결정/);
  assert.equal(o.tradePrecision({ min_scored: 20, round_trips: { ...t.round_trips, buys: 20, buy_wins: 12 } }).rows[0].value, "60% (20번 중 12번)");
});

test("the rule card shows the stored decision of the last day", () => {
  assert.equal(o.today(null), null);
  assert.equal(o.today({ position: { log: [] } }), null);
  const r = o.today({ position: { log: [{ day: "2026-12-28", forecast: -0.0041, action: "sell" }, { day: "2026-12-24", forecast: 0.001, action: "wait" }] } });
  assert.deepEqual([r.value, r.tone], ["판다", "down"]);
  assert.match(r.note, /12월 28일 · 예측 −0\.41%/);
});

test("the theme script follows a saved choice, else the device", async () => {
  const { THEME_SCRIPT, nextTheme } = await load("../../app/theme.js");
  const run = (saved, device) => {
    const document = { documentElement: { dataset: {} } };
    const localStorage = { getItem: () => { if (saved === "blocked") throw new Error("blocked"); return saved; } };
    new Function("window", "document", "localStorage", THEME_SCRIPT)({ matchMedia: () => ({ matches: device, addEventListener() {} }) }, document, localStorage);
    return document.documentElement.dataset.theme;
  };
  assert.deepEqual([run(null, true), run(null, false), run("light", true), run("dark", false), run("blocked", true), run("odd", false)],
    ["dark", "light", "light", "dark", "dark", "light"]);
  assert.deepEqual([nextTheme("dark"), nextTheme("light")], ["light", "dark"]);
});
