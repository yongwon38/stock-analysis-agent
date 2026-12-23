"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";

const NAMES = {
  hist_mean: "과거 평균",
  rw: "랜덤워크",
  garch_t: "GARCH-t",
  arimax: "ARIMAX",
  var: "VAR",
  elastic_net: "Elastic Net",
  lgbm: "LightGBM",
  xgb: "XGBoost",
  tcn: "TCN",
  itransformer: "iTransformer",
  timexer: "TimeXer",
  tchin_p1: "T-CHIN P1 (변수별 효과)",
  tchin_p2: "T-CHIN P2 (변수 간 관계)",
  tchin_p3: "T-CHIN P3 (시장 상황 반영)"
};
const HORIZON_NOTE = { 1: "다음 거래일", 5: "약 1주", 20: "약 1개월", 60: "약 3개월", 120: "약 6개월" };

const nameOf = (m) => NAMES[m] || m;
const missing = (v) => v === null || v === undefined;
const pct = (v, digits = 1, sign = false) => {
  if (missing(v)) return "–";
  const n = Number((v * 100).toFixed(digits)) || 0; // "|| 0" turns -0 into 0
  return `${sign && n > 0 ? "+" : ""}${n.toFixed(digits)}%`;
};
const man = (v) => {
  const m = Math.round(v / 10000);
  const eok = Math.floor(m / 10000);
  const rest = m % 10000;
  if (!eok) return m ? `${m.toLocaleString("ko-KR")}만` : "0";
  return `${eok}억${rest ? ` ${rest.toLocaleString("ko-KR")}만` : ""}`;
};
const won = (v) => (missing(v) ? "–" : `${man(v)} 원`);

function verdict(lo, hi) {
  if (missing(lo) || missing(hi)) return null;
  if (Math.abs(lo) < 1e-9 && Math.abs(hi) < 1e-9) return { text: "보유와 같음", cls: "" };
  if (lo > 0) return { text: "유의하게 좋음", cls: "success" };
  if (hi < 0) return { text: "유의하게 나쁨", cls: "failed" };
  return { text: "차이 불확실", cls: "" };
}

export default function PerformanceView({ data, standalone = false }) {
  const [horizon, setHorizon] = useState(data.horizons[0]);
  const [model, setModel] = useState(() => best(data, data.horizons[0]).model);
  const hold = data.buy_and_hold;
  const rows = data.rows.filter((r) => r.horizon === horizon).sort((a, b) => b.final_krw - a.final_krw);
  const row = rows.find((r) => r.model === model);
  const alwaysUp = rows.find((r) => !missing(r.dir_always_up_rate))?.dir_always_up_rate;
  const v = verdict(row.excess_ci_lo, row.excess_ci_hi);

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">삼성전자 · 검증 중인 모델</p>
          <h1>모델 성능</h1>
        </div>
        {standalone ? null : <Link className="navLink" href="/">시장 데이터</Link>}
      </header>

      <div className="notice">
        과거 자료로 계산한 가상 결과이며 앞으로의 수익을 뜻하지 않습니다. 세금·수수료·슬리피지는 빠져 있어,
        거래가 많은 모델은 실제보다 좋게 보입니다. 매매 기간은 {data.simulation.start} ~ {data.simulation.end}입니다.
      </div>

      <div className="tabs" role="group" aria-label="예측 기간">
        {data.horizons.map((h) => (
          <button key={h} type="button" aria-pressed={h === horizon} onClick={() => setHorizon(h)}>
            <strong>{h}일 뒤</strong>
            <span>{HORIZON_NOTE[h]}</span>
          </button>
        ))}
      </div>

      <section className="panel perfChart">
        <div className="panelHeader">
          <div>
            <h2>1,000만 원의 변화</h2>
            <p>예측대로 사고팔았을 때와 삼성전자를 그냥 보유했을 때 · {horizon}일 예측</p>
          </div>
          <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="모델 선택">
            {rows.map((r) => <option key={r.model} value={r.model}>{nameOf(r.model)}</option>)}
          </select>
        </div>
        <div className="perfStats">
          <Stat label={nameOf(model)} value={won(row.final_krw)} sub={`연평균 ${pct(row.cagr)}`} mark="model" />
          <Stat label="그냥 보유" value={won(hold.final_krw)} sub={`연평균 ${pct(hold.cagr)}`} mark="hold" />
          <Stat label="최대 손실" value={pct(row.max_drawdown)} sub={`그냥 보유 ${pct(hold.max_drawdown)}`} />
          <Stat label="보유와 비교" value={v ? v.text : "–"} sub={`매수·매도 ${row.n_trades.toLocaleString("ko-KR")}건`} />
        </div>
        <EquityChart dates={data.curve_dates} model={data.curves[`${model}|${horizon}`]}
          hold={data.curves["buy_and_hold|0"]} name={nameOf(model)} />
      </section>

      <section className="tableSection">
        <div className="sectionHeader">
          <div>
            <h2>{horizon}일 뒤 예측 모델 비교</h2>
            <span>최종 금액이 큰 순서 · 줄을 누르면 위 그래프가 바뀝니다</span>
          </div>
        </div>
        <div className="tableWrap">
          <table className="perfTable">
            <thead>
              <tr>
                <th>모델</th><th>최종 금액</th><th>보유와 비교</th><th>최대 손실</th>
                <th>방향 적중률</th><th>매수 정밀도</th><th>하락 재현율</th><th>오차 감소율</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const s = verdict(r.excess_ci_lo, r.excess_ci_hi);
                return (
                  <tr key={r.model} className={r.model === model ? "selected" : ""} onClick={() => setModel(r.model)}>
                    <td>
                      <button type="button" className="rowButton" aria-pressed={r.model === model}>{nameOf(r.model)}</button>
                    </td>
                    <td>{won(r.final_krw)}</td>
                    <td>{s ? <span className={`status ${s.cls}`}>{s.text}</span> : "–"}</td>
                    <td>{pct(r.max_drawdown)}</td>
                    <td>{pct(r.dir_hit_rate)}</td>
                    <td>{pct(r.dir_precision_up)}</td>
                    <td>{pct(r.dir_hit_rate_when_down)}</td>
                    <td>{pct(r.r2_oos, 1, true)}</td>
                  </tr>
                );
              })}
              <tr className="reference">
                <td>기준: 그냥 보유 / 매번 “오른다”</td>
                <td>{won(hold.final_krw)}</td><td>–</td><td>{pct(hold.max_drawdown)}</td>
                <td>{pct(alwaysUp)}</td><td>{pct(alwaysUp)}</td><td>{pct(0)}</td><td>–</td>
              </tr>
            </tbody>
          </table>
        </div>
        <dl className="glossary">
          <div><dt>방향 적중률</dt><dd>올랐는지 떨어졌는지를 맞힌 비율</dd></div>
          <div><dt>매수 정밀도</dt><dd>“오른다”고 했을 때 실제로 오른 비율</dd></div>
          <div><dt>하락 재현율</dt><dd>실제로 떨어진 경우 중 미리 맞힌 비율</dd></div>
          <div><dt>오차 감소율</dt><dd>과거 평균으로 예측할 때보다 오차가 줄어든 정도. 0보다 크면 더 정확</dd></div>
        </dl>
      </section>

      <section className="tableSection">
        <div className="sectionHeader">
          <div>
            <h2>모든 기간의 최종 금액</h2>
            <span>1,000만 원 시작 · 그냥 보유 {won(hold.final_krw)} · 굵은 글씨는 보유보다 많은 경우</span>
          </div>
        </div>
        <div className="tableWrap">
          <table className="perfTable">
            <thead><tr><th>모델</th>{data.horizons.map((h) => <th key={h}>{h}일</th>)}</tr></thead>
            <tbody>
              {[...new Set(data.rows.map((r) => r.model))].map((m) => (
                <tr key={m}>
                  <td>{nameOf(m)}</td>
                  {data.horizons.map((h) => {
                    const r = data.rows.find((x) => x.model === m && x.horizon === h);
                    const more = r && r.final_krw > hold.final_krw * 1.0001;
                    return <td key={h}>{r ? (more ? <strong>{won(r.final_krw)}</strong> : won(r.final_krw)) : "–"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <p className="provenance">
        예측 기간 {data.forecast_period.join(" ~ ")} · 데이터 {data.snapshot} · 실행 {data.runs.join(", ")}
      </p>
    </main>
  );
}

function best(data, h) {
  return data.rows.filter((r) => r.horizon === h).reduce((a, b) => (b.final_krw > a.final_krw ? b : a));
}

function Stat({ label, value, sub, mark }) {
  return (
    <div className="perfStat">
      <span>{mark ? <i className={`key ${mark}`} /> : null}{label}</span>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  );
}

function EquityChart({ dates, model, hold, name }) {
  const ref = useRef(null);
  const [at, setAt] = useState(null);
  const [W, setW] = useState(1000);
  useEffect(() => {
    const svg = ref.current.querySelector("svg");
    const watch = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))));
    watch.observe(svg);
    return () => watch.disconnect();
  }, []);
  const H = 300, L = 72, R = 12, T = 12, B = 28;
  const n = dates.length;
  const rawMax = Math.max(...model, ...hold);
  const step = [1e7, 2e7, 2.5e7, 5e7, 1e8, 2e8, 5e8].find((s) => rawMax / s <= 5) || 1e9;
  const top = Math.ceil(rawMax / step) * step;
  const x = (i) => L + (i / (n - 1)) * (W - L - R);
  const y = (v) => H - B - (v / top) * (H - T - B);
  const path = (a) => a.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step);
  const years = dates.map((d, i) => [d, i])
    .filter(([d, i]) => i > 0 && d.slice(0, 4) !== dates[i - 1].slice(0, 4) && Number(d.slice(0, 4)) % (W < 600 ? 5 : 2) === 0);

  const move = (e) => {
    const box = ref.current.querySelector("svg").getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    setAt(Math.min(n - 1, Math.max(0, Math.round(((px - L) / (W - L - R)) * (n - 1)))));
  };
  const key = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    setAt((i) => Math.min(n - 1, Math.max(0, (i ?? n - 1) + d)));
  };

  return (
    <div className="equity" ref={ref} onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onKeyDown={key} onBlur={() => setAt(null)}
        aria-label={`${name}과 그냥 보유의 금액 변화. 좌우 화살표로 날짜를 옮깁니다.`}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="gridLine" x1={L} x2={W - R} y1={y(t)} y2={y(t)} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end">{man(t)}</text>
          </g>
        ))}
        {years.map(([d, i]) => <text key={d} x={x(i)} y={H - 8} textAnchor="middle">{d.slice(0, 4)}</text>)}
        <path className="eqLine hold" d={path(hold)} />
        <path className="eqLine model" d={path(model)} />
        {at !== null ? (
          <g>
            <line className="cross" x1={x(at)} x2={x(at)} y1={T} y2={H - B} />
            <circle className="dot hold" cx={x(at)} cy={y(hold[at])} r="5" />
            <circle className="dot model" cx={x(at)} cy={y(model[at])} r="5" />
          </g>
        ) : null}
      </svg>
      {at !== null ? (
        <div className={`tip ${at > n / 2 ? "left" : ""}`} style={{ left: `${16 + x(at)}px` }} role="status">
          <b>{dates[at]}</b>
          <span><i className="key model" />{name} {won(model[at])}</span>
          <span><i className="key hold" />그냥 보유 {won(hold[at])}</span>
        </div>
      ) : null}
    </div>
  );
}
