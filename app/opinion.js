// Words and formats for saved forecasts. The opinion itself is decided and stored by the daily job
// (configs/serving.yaml: at most 45% down, at least 55% up), so past records keep the rule of their day.
export const HORIZONS = { 1: "1일 뒤", 5: "5일 뒤", 20: "약 1개월 뒤", 60: "약 3개월 뒤", 120: "약 6개월 뒤" };
export const OPINIONS = {
  up: "오를 가능성이 더 커요",
  down: "내릴 가능성이 더 커요",
  neutral: "방향이 뚜렷하지 않아요"
};
const LATE_DAYS = 5; // a weekend plus holidays

export const won = (v) => `${Math.round(v).toLocaleString("ko-KR")}원`;
export const percent = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const day = (text) => {
  const [y, m, d] = text.split("-").map(Number);
  return `${y}년 ${m}월 ${d}일`;
};

/** Today screen: one sentence and a note. */
export function headline(latest, now) {
  const one = latest.find((r) => r.horizon === 1);
  if (!one) return null;
  const age = Math.floor((now - new Date(`${one.as_of_date}T00:00:00+09:00`)) / 86400000);
  const late = age > LATE_DAYS;
  return {
    title: late ? "새 예측이 늦어지고 있어요" : `삼성전자, 다음 거래일은 ${OPINIONS[one.opinion]}`,
    note: `${day(one.as_of_date)} 종가까지 보고 만든 예측이에요.${late ? " 지금은 참고하지 마세요." : ""}`,
    late
  };
}

/** Change of the 1-day probability in percentage points against the previous saved forecast of the same model. */
export function change(latest, previous) {
  const a = latest.find((r) => r.horizon === 1);
  const b = previous.find((r) => r.horizon === 1);
  if (!a || !b || a.version !== b.version) return null;
  const diff = Math.round((a.prob_up - b.prob_up) * 1000) / 10;
  return { from: b.as_of_date, text: diff === 0 ? "변화 없음" : `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)}%p` };
}

/** Rows for one horizon of the summary. Ratios appear only from ``min`` scored forecasts on. */
export function scores(s, min) {
  if (!s || !s.n) return [{ label: "채점한 예측", value: "아직 없음" }];
  const rows = [{ label: "채점한 예측", value: `${s.n}번` }];
  const ready = s.n >= min;
  const rate = (hits, n) => (ready && n ? `${percent(hits / n)} (${n}번 중 ${hits}번)` : `${n}번 중 ${hits}번`);
  rows.push({ label: "예측 범위 안에 들어온 횟수", note: "80%가 목표예요", value: rate(s.in_range, s.n) });
  rows.push(s.up_calls
    ? { label: "오른다고 했을 때 맞힘", note: `실제로 오른 날 ${rate(s.actual_up, s.n)}`, value: rate(s.up_hits, s.up_calls) }
    : { label: "오른다고 한 예측", value: "없음" });
  rows.push(s.down_calls
    ? { label: "내린다고 했을 때 맞힘", note: `실제로 내린 날 ${rate(s.actual_down, s.n)}`, value: rate(s.down_hits, s.down_calls) }
    : { label: "내린다고 한 예측", value: "없음" });
  rows.push({ label: "예측력 (R²)", note: "0보다 크면 과거평균보다 나아요", value: ready && s.r2 != null ? percent(s.r2, 2) : `${min}번부터 보여드려요` });
  return rows;
}

/** Outcome of one saved forecast in words. */
export function outcome(r) {
  if (!r.scored) return { text: "결과를 기다리는 중", tone: "muted" };
  if (r.realized_return === null) return { text: "거래가 없어 채점하지 않음", tone: "muted" };
  const move = Math.exp(r.realized_return) - 1;
  const text = `${move > 0 ? "+" : move < 0 ? "−" : ""}${Math.abs(move * 100).toFixed(2)}%`;
  return { text, tone: move > 0 ? "up" : move < 0 ? "down" : "muted", verdict: verdict(r, move) };
}

function verdict(r, move) {
  if (r.opinion !== "neutral") return (r.opinion === "up" ? move > 0 : move < 0) ? "맞음" : "틀림";
  const end = r.base_price * (1 + move);
  return end >= r.price_low && end <= r.price_high ? "범위 안" : "범위 밖";
}

const ACTIONS = { buy: ["산다", "up"], sell: ["판다", "down"], keep: ["그대로 · 보유 중"], wait: ["그대로 · 현금"] };
const signed = (v, digits = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(digits)}%`;

// R0 under the same rule on 2007-10-05 to 2024-12-18: experiments/trade_precision/by_model.csv (a test compares the numbers).
export const PAST = { buys: 107, buy: 0.589, buy_chance: 0.505, sell: 0.557, sell_chance: 0.442 };

/** Precision on the days the rule traded: counted by the daily job, only words here. */
export function tradePrecision(t) {
  const r = t?.round_trips;
  const min = t?.min_scored;
  const row = (label, hits, n, past, chance) => ({
    label,
    note: `과거 시험 ${percent(past)}, 아무 때나 했다면 ${percent(chance)}`,
    value: !n ? "아직 없음" : n >= min ? `${percent(hits / n)} (${n}번 중 ${hits}번)` : `${n}번 중 ${hits}번`
  });
  return {
    rows: [
      row("산 뒤 이익을 보고 판 횟수", r?.buy_wins, r?.buys, PAST.buy, PAST.buy_chance),
      row("판 뒤 더 싸게 다시 산 횟수", r?.sell_wins, r?.sells, PAST.sell, PAST.sell_chance)
    ],
    log: (r?.log || []).map((x) => ({
      label: `${day(x.day)} ${x.kind === "buy" ? "매수" : "매도"} 결정`,
      note: `${day(x.until)}에 ${x.kind === "buy" ? "팔기로" : "다시 사기로"} 결정`,
      value: `${signed(x.result)} · ${x.result > 0 ? "성공" : "실패"}`,
      tone: x.result > 0 ? "up" : x.result < 0 ? "down" : "muted"
    }))
  };
}

// configs/hr_chin_band.yaml and configs/serving.yaml (a test compares the number)
export const RULES = [
  { label: "산다", note: "다음 거래일 예측이 이보다 높을 때", value: "+0.30% 초과", tone: "up" },
  { label: "판다", note: "다음 거래일 예측이 이보다 낮을 때", value: "−0.30% 미만", tone: "down" },
  { label: "그대로 둔다", note: "보유 중이면 계속 보유, 현금이면 계속 현금", value: "그 사이" }
];

/** What the rule said for the last trading day of the record, or null before the first one. */
export function today(t) {
  const r = t?.position?.log?.[0];
  if (!r) return null;
  const [value, tone] = ACTIONS[r.action];
  return { label: "가장 최근 판단", note: `${day(r.day)} · ${r.forecast === null ? "저장된 예측이 없음" : `예측 ${signed(r.forecast)}`}`, value, tone };
}

/** Rows of the virtual trading record. The daily job decided every action; only words are added here. */
export function trading(t) {
  const { position: p, signals: s, money: m, min_scored: min } = t;
  const rate = (hits, n) => (s.n >= min && n ? `${percent(hits / n)} (${n}번 중 ${hits}번)` : `${n}번 중 ${hits}번`);
  const call = (label, hits, n, word, actual) => (n
    ? { label: `${label} 신호가 맞은 횟수`, note: `실제로 ${word} 날 ${rate(actual, s.n)}`, value: rate(hits, n) }
    : { label: `${label} 신호`, value: "아직 없음" });
  return {
    now: [
      { label: "지금 상태", note: `${day(p.as_of)} 종가까지 보고 정했어요`, value: p.held ? "보유 중" : "현금" },
      { label: "사고판 횟수", note: p.last_change ? `마지막은 ${day(p.last_change)}에 결정` : "", value: `${p.trades}번` },
      call("산다", s.up_hits, s.up, "오른", s.actual_up),
      call("판다", s.down_hits, s.down, "내린", s.actual_down)
    ],
    money: m ? [
      { label: "규칙대로 한 결과", note: `비용이 없다면 ${won(m.model)}`, value: won(m.model_cost) },
      { label: "계속 보유한 결과", note: `비용이 없다면 ${won(m.hold)}`, value: won(m.hold_cost) }
    ] : [],
    period: m ? `${day(m.from)}부터 ${day(m.to)}까지` : null,
    log: p.log.map((r) => {
      const [value, tone] = ACTIONS[r.action];
      return { label: day(r.day), note: r.forecast === null ? "저장된 예측이 없음" : `다음 거래일 예측 ${signed(r.forecast)}`, value, tone };
    })
  };
}
