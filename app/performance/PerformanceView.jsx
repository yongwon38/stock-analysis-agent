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
  tchin_p3: "T-CHIN P3 (시장 상황 반영)",
  momentum: "단순 전략: 최근 1년 많이 오른 종목",
  own_mean: "단순 전략: 과거 평균이 높은 종목"
};
const HORIZON_NOTE = { 1: "다음 거래일", 5: "약 1주", 20: "약 1개월", 60: "약 3개월", 120: "약 6개월" };
const RULES = { switch: "전부/전무", weight: "비중 조절", top: "상위 20% 매수" };
const VERDICT = {
  reliable: { text: "믿을 만함", cls: "success" },
  uncertain: { text: "아직 불확실", cls: "" },
  worse: { text: "기준보다 못함", cls: "failed" }
};
const size = (view) => view.slice(1);
const viewName = (v) => (v === "samsung" ? "삼성전자만" : v === "holdout" ? "학습에 안 쓴 종목" : `거래 상위 ${size(v)}종목`);
const benchName = (v) => (v === "samsung" ? "삼성전자 보유" : "전 종목 똑같이 보유");
const viewNote = (v) => (v === "samsung"
  ? "예측에 따라 삼성전자를 사고팔았을 때"
  : v === "holdout"
    ? "모델이 한 번도 배우지 않은 종목 가운데 예측이 높은 상위 20%를 샀을 때"
    : `해마다 거래가 많은 ${size(v)}종목 가운데 예측이 높은 상위 20%를 샀을 때`);

function nameOf(m) {
  const panel = m.match(/^(tchin_p\d)_n(\d+)$/);
  return panel ? `T-CHIN ${panel[1].slice(-2).toUpperCase()} · ${panel[2]}종목 학습` : NAMES[m] || m;
}
const missing = (v) => v === null || v === undefined;
const pct = (v, digits = 1, sign = false) => {
  if (missing(v)) return "–";
  const n = Number((v * 100).toFixed(digits)) || 0; // "|| 0" turns -0 into 0
  return `${sign && n > 0 ? "+" : ""}${n.toFixed(digits)}%`;
};
const num = (v, digits = 2) => (missing(v) ? "–" : (Number(v.toFixed(digits)) || 0).toFixed(digits));
const man = (v) => {
  const m = Math.round(v / 10000);
  const eok = Math.floor(m / 10000);
  const rest = m % 10000;
  if (!eok) return m ? `${m.toLocaleString("ko-KR")}만` : "0";
  return `${eok}억${rest ? ` ${rest.toLocaleString("ko-KR")}만` : ""}`;
};
const won = (v) => (missing(v) ? "–" : `${man(v)} 원`);
const idOf = (r) => `${r.model}|${r.horizon}|${r.rule}`;

export default function PerformanceView({ data: file, standalone = false }) {
  const [view, setView] = useState("samsung");
  const periods = file.views[view];
  const years = periods.filter((p) => p.id !== "all");
  const all = periods.find((p) => p.id === "all");
  const [wantedPeriod, setPeriod] = useState(years[0].id);
  const data = periods.find((p) => p.id === wantedPeriod) || years[0];
  const period = data.id;
  const oneYear = period !== "all";
  const [wantedHorizon, setHorizon] = useState(data.horizons[0]);
  const horizon = data.horizons.includes(wantedHorizon) ? wantedHorizon : data.horizons[0];
  const [picked, setPicked] = useState(null); // "model|rule"

  const rows = data.rows.filter((r) => r.horizon === horizon).sort((a, b) => (b.sharpe ?? -99) - (a.sharpe ?? -99));
  // before a pick: the best of the whole period, not the winner of the shown year
  const first = all.rows.filter((r) => r.horizon === horizon && rows.some((x) => idOf(x) === idOf(r)))
    .sort((a, b) => (b.sharpe ?? -99) - (a.sharpe ?? -99))[0];
  const row = rows.find((r) => `${r.model}|${r.rule}` === picked) || rows.find((r) => first && idOf(r) === idOf(first)) || rows[0];
  const id = idOf(row);
  const whole = all.rows.find((r) => idOf(r) === id);
  const bench = data.benchmark.find((b) => b.horizon === horizon);
  const benchKey = `benchmark|${horizon}`;
  const benchLabel = benchName(view);
  const label = nameOf(row.model);
  const hidden = all.horizons.filter((h) => !data.horizons.includes(h));
  const reliable = all.rows.filter((r) => r.verdict === "reliable").length;
  const pick = (r) => setPicked(`${r.model}|${r.rule}`);
  const series = [
    { name: label, cls: "model", key: id },
    { name: benchLabel, cls: "hold", key: benchKey },
    { name: "코스피 지수", cls: "kospi", key: "kospi" }
  ].filter((s) => data.curves[s.key]);

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">검증 중인 모델 · 과거 가상 매매</p>
          <h1>모델 성능</h1>
        </div>
        {standalone ? null : <Link className="navLink" href="/status/data">시장 데이터</Link>}
      </header>

      <div className="perfFilters">
        <label>투자 대상
          <select value={view} onChange={(e) => { setView(e.target.value); setPicked(null); }}>
            {Object.keys(file.views).map((v) => <option key={v} value={v}>{viewName(v)}</option>)}
          </select>
        </label>
        <label>매매 기간
          <select value={period} onChange={(e) => setPeriod(e.target.value)}>
            {years.map((p, i) => <option key={p.id} value={p.id}>{p.id}년{i ? "" : " (가장 최근)"}</option>)}
            <option value="all">전체 {all.start.slice(0, 4)}~{all.end.slice(0, 4)}년</option>
          </select>
        </label>
        <label>예측 기간
          <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))}>
            {data.horizons.map((h) => <option key={h} value={h}>{h}일 뒤 ({HORIZON_NOTE[h]})</option>)}
          </select>
        </label>
        <label className="wide">모델과 매매 방식
          <select value={`${row.model}|${row.rule}`} onChange={(e) => setPicked(e.target.value)}>
            {rows.map((r) => (
              <option key={idOf(r)} value={`${r.model}|${r.rule}`}>
                {nameOf(r.model)}{view === "samsung" ? ` · ${RULES[r.rule]}` : ""}
              </option>
            ))}
          </select>
        </label>
      </div>

      <section className="panel perfChart">
        <Headline row={row} bench={bench} whole={whole} benchLabel={benchLabel} oneYear={oneYear} period={period}
          total={all.rows.length} reliable={reliable} />
        <div className="perfStats">
          <Stat label="1,000만 원이" value={won(row.final_krw)} sub={`${benchLabel} ${won(bench.final_krw)}`} />
          <Stat label="샤프 지수" value={num(row.sharpe)} sub={`${benchLabel} ${num(bench.sharpe)} · 높을수록 좋음`} />
          <Stat label="알파 (연)" value={pct(row.alpha, 1, true)} sub="시장 움직임을 빼고 남은 수익" />
          <Stat label="최대 낙폭" value={pct(row.max_drawdown)} sub={`${benchLabel} ${pct(bench.max_drawdown)}`} />
        </div>
        <p className="perfNote">
          {viewNote(view)} · {data.start} ~ {data.end}
          {oneYear ? " · 첫 거래일에 1,000만 원으로 새로 시작" : ""}
          {hidden.length ? ` · ${hidden.join("일·")}일 예측은 이 해의 결과가 다 나오지 않아 뺐습니다` : ""}
        </p>
      </section>

      <section className="panel perfChart">
        <div className="panelHeader"><div><h2>누적 수익</h2><p>1,000만 원의 변화</p></div></div>
        <Legend series={series} />
        <LineChart key={`eq${view}${period}`} dates={data.dates} oneYear={oneYear} title="금액 변화"
          series={series.map((s) => ({ ...s, values: data.curves[s.key].map((v) => v * 1e4) }))}
          axis={man} format={won} height={280} fromZero={!oneYear} />
        <div className="panelHeader second"><div><h2>낙폭</h2><p>그때까지의 가장 높은 금액에서 얼마나 떨어져 있었는지</p></div></div>
        <LineChart key={`dd${view}${period}`} dates={data.dates} oneYear={oneYear} title="낙폭"
          series={series.filter((s) => s.cls !== "kospi").map((s) => ({ ...s, values: data.drawdowns[s.key].map((v) => v / 1000) }))}
          axis={(v) => pct(v, 0)} format={(v) => pct(v)} height={180} fromZero />
      </section>

      <Heatmap all={all} id={id} label={label} rule={RULES[row.rule]} horizon={horizon} />

      <section className="tableSection">
        <div className="sectionHeader">
          <div>
            <h2>모델 순위 · {horizon}일 뒤 예측 · {oneYear ? `${period}년` : "전체 기간"}</h2>
            <span>샤프 지수가 높은 순서 · 이름을 누르면 위 그래프가 바뀝니다</span>
          </div>
        </div>
        <div className="tableWrap">
          <table className="perfTable">
            <thead>
              <tr>
                <th>모델</th>{view === "samsung" ? <th>매매 방식</th> : null}<th>샤프</th><th>최종 금액</th><th>알파 (연)</th>
                <th>최대 낙폭</th><th>비용 0.05%일 때 금액</th><th>비용 0.15%일 때 금액</th><th>전체 기간 판정</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const v = VERDICT[all.rows.find((x) => idOf(x) === idOf(r))?.verdict];
                return (
                  <tr key={idOf(r)} className={idOf(r) === id ? "selected" : ""}>
                    <td><button type="button" className="rowButton" aria-pressed={idOf(r) === id} onClick={() => pick(r)}>{nameOf(r.model)}</button></td>
                    {view === "samsung" ? <td>{RULES[r.rule]}</td> : null}
                    <td>{num(r.sharpe)}</td><td>{won(r.final_krw)}</td><td>{pct(r.alpha, 1, true)}</td><td>{pct(r.max_drawdown)}</td>
                    <td>{won(r.costs[1].final_krw)}</td><td>{won(r.costs[2].final_krw)}</td>
                    <td>{v ? <span className={`status ${v.cls}`}>{v.text}</span> : "기준과 같음"}</td>
                  </tr>
                );
              })}
              <tr className="reference">
                <td>기준: {benchLabel}</td>{view === "samsung" ? <td>–</td> : null}
                <td>{num(bench.sharpe)}</td><td>{won(bench.final_krw)}</td><td>–</td><td>{pct(bench.max_drawdown)}</td>
                <td>{won(bench.costs[1].final_krw)}</td><td>{won(bench.costs[2].final_krw)}</td><td>–</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <YearTable years={years} id={id} label={label} horizon={horizon} benchLabel={benchLabel} onPick={setPeriod} />

      <details className="panel perfMore">
        <summary>예측 정확도와 세부 지표 보기</summary>
        <Detail rows={rows} view={view} selected={id} />
      </details>

      <details className="panel perfMore">
        <summary>계산 방법과 용어</summary>
        <dl className="glossary">
          <div><dt>샤프 지수</dt><dd>출렁임 한 단위당 얻은 수익. 많이 벌어도 심하게 출렁이면 낮아집니다.</dd></div>
          <div><dt>알파</dt><dd>기준과 함께 움직인 몫을 빼고 모델이 따로 번 연 수익.</dd></div>
          <div><dt>판정</dt><dd>알파의 t값이 3 이상이고, 여러 전략 중 운으로 1등이 됐을 가능성을 고려한 확률이 95% 이상이면 “믿을 만함”. 알파가 0 이하면 “기준보다 못함”. 전체 기간으로만 판정합니다.</dd></div>
          <div><dt>매매 시점</dt><dd>장 마감 뒤 나온 예측으로 다음 거래일 시가에 사고팝니다. 돈을 예측 기간만큼 나눠 매일 한 몫씩 새 예측에 맞춥니다.</dd></div>
          {view === "samsung" ? <div><dt>전부/전무</dt><dd>오른다고 예측하면 모두 사고, 아니면 모두 팝니다.</dd></div> : null}
          {view === "samsung" ? <div><dt>비중 조절</dt><dd>예상 수익이 크고 불확실성이 작을수록 많이 삽니다.</dd></div> : null}
          <div><dt>비용</dt><dd>사고팔 때마다 금액의 0%, 0.05%, 0.15%를 뗐을 때의 결과입니다. 따로 적지 않은 숫자는 비용 0%입니다.</dd></div>
        </dl>
      </details>

      <div className="notice">
        과거 자료로 계산한 가상 결과이며 앞으로의 수익을 뜻하지 않습니다. {file.locked_from} 이후는 최종 시험용으로 남겨 둔 기간이라 아직 성적이 없습니다.
      </div>
      <p className="provenance">데이터 {file.snapshot} · 실행 {file.runs.join(", ")}</p>
    </main>
  );
}

function Headline({ row, bench, whole, benchLabel, oneYear, period, total, reliable }) {
  const diff = Math.round((row.final_krw - bench.final_krw) / 10000);
  const money = !diff ? `${benchLabel}와 금액이 같습니다` : `${benchLabel}보다 ${man(Math.abs(diff) * 1e4)} 원 ${diff > 0 ? "더 벌었습니다" : "덜 벌었습니다"}`;
  const v = VERDICT[whole?.verdict];
  const trust = !whole ? "" : !v ? "전체 기간에도 기준과 똑같이 움직였습니다."
    : whole.verdict === "reliable" ? "전체 기간으로 보면 운으로 보기 어려운 성과입니다."
      : whole.verdict === "worse" ? "전체 기간으로 보면 기준보다 못합니다."
        : `전체 기간으로 봐도 실력인지 운인지 아직 구분되지 않습니다 (운을 고려한 확률 ${pct(whole.luck_adjusted, 0)}, 기준 95%).`;
  return (
    <div className="headline">
      {v ? <span className={`status ${v.cls}`}>전체 기간 판정: {v.text}</span> : null}
      <h2>{oneYear ? `${period}년에 ` : "전체 기간에 "}{money}</h2>
      <p>{trust} 이 투자 대상에서 시험한 전략 {total}개 중 믿을 만한 것은 {reliable}개입니다.</p>
    </div>
  );
}

function Stat({ label, value, sub }) {
  return <div className="perfStat"><span>{label}</span><strong>{value}</strong><small>{sub}</small></div>;
}

function Legend({ series }) {
  return <div className="legend">{series.map((s) => <span key={s.cls}><i className={`key ${s.cls}`} />{s.name}</span>)}</div>;
}

function Heatmap({ all, id, label, rule, horizon }) {
  const values = all.monthly[id];
  if (!values) return null;
  const table = {};
  values.forEach((v, i) => {
    const d = all.dates[i + 1];
    (table[d.slice(0, 4)] ||= {})[Number(d.slice(5, 7))] = v / 1000;
  });
  const years = Object.keys(table).sort().reverse();
  const shade = (v) => {
    const s = Math.min(1, Math.abs(v) / 0.15);
    return { background: v === 0 ? "#f1f3f5" : `rgba(${v > 0 ? "214,64,60" : "37,111,205"},${(0.08 + 0.6 * s).toFixed(2)})` };
  };
  return (
    <section className="tableSection">
      <div className="sectionHeader">
        <div>
          <h2>월별 수익률 · 전체 기간</h2>
          <span>{label} · {rule} · {horizon}일 예측 · 빨강은 이익, 파랑은 손실 (단위 %)</span>
        </div>
      </div>
      <div className="tableWrap">
        <table className="heat">
          <thead><tr><th>연도</th>{Array.from({ length: 12 }, (_, i) => <th key={i}>{i + 1}월</th>)}<th>합계</th></tr></thead>
          <tbody>
            {years.map((y) => {
              const total = Object.values(table[y]).reduce((a, v) => a * (1 + v), 1) - 1;
              return (
                <tr key={y}>
                  <th>{y}</th>
                  {Array.from({ length: 12 }, (_, i) => {
                    const v = table[y][i + 1];
                    return missing(v) ? <td key={i} /> : <td key={i} style={shade(v)} title={`${y}년 ${i + 1}월 ${pct(v, 1, true)}`}>{num(v * 100, 1)}</td>;
                  })}
                  <td className="sum">{num(total * 100, 1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function YearTable({ years, id, label, horizon, benchLabel, onPick }) {
  const rows = years.map((p) => ({ id: p.id, r: p.rows.find((x) => idOf(x) === id), b: p.benchmark.find((x) => x.horizon === horizon) }));
  const gap = (x) => Math.round((x.r.final_krw - x.b.final_krw) / 10000);
  const full = rows.filter((x) => x.r && x.b);
  return (
    <section className="tableSection">
      <div className="sectionHeader">
        <div>
          <h2>해마다 새로 시작했다면 · {label}</h2>
          <span>{full.length}년 중 기준을 이긴 해 {full.filter((x) => gap(x) > 0).length}번, 진 해 {full.filter((x) => gap(x) < 0).length}번 · 연도를 누르면 그 해가 열립니다</span>
        </div>
      </div>
      <div className="tableWrap">
        <table className="perfTable">
          <thead><tr><th>연도</th><th>모델대로 매매</th><th>{benchLabel}</th><th>차이</th><th>샤프</th><th>최대 낙폭</th></tr></thead>
          <tbody>
            {full.map((x) => (
              <tr key={x.id}>
                <td><button type="button" className="rowButton" onClick={() => { onPick(x.id); window.scrollTo({ top: 0 }); }}>{x.id}년</button></td>
                <td>{won(x.r.final_krw)}</td><td>{won(x.b.final_krw)}</td>
                <td>{gap(x) ? `${gap(x) > 0 ? "+" : "−"}${man(Math.abs(gap(x)) * 1e4)} 원` : "같음"}</td>
                <td>{num(x.r.sharpe)}</td><td>{pct(x.r.max_drawdown)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Detail({ rows, view, selected }) {
  const samsung = view === "samsung";
  const list = samsung ? rows.filter((r) => r.rule === "switch") : rows;
  const cols = samsung
    ? [["방향 적중률", (r) => pct(r.dir_hit_rate)], ["매번 “오른다”일 때", (r) => pct(r.dir_always_up_rate)], ["매수 정밀도", (r) => pct(r.dir_precision_up)],
      ["하락 재현율", (r) => pct(r.dir_hit_rate_when_down)], ["오차 감소율", (r) => pct(r.r2_oos, 1, true)]]
    : [["순위 상관 (IC)", (r) => num(r.rank_ic, 3)], ["IC 안정성", (r) => num(r.icir)], ["IC t값", (r) => num(r.rank_ic_t, 1)],
      ["상위−하위 20% 차이", (r) => pct(r.quintile_spread, 2, true)]];
  cols.push(["연평균 수익률", (r) => pct(r.cagr)], ["알파 t값", (r) => num(r.alpha_t, 1)], ["베타", (r) => num(r.beta)],
    ["투자 비중", (r) => pct(r.exposure, 0)], ["연 회전율", (r) => `${num(r.turnover_per_year, 1)}배`]);
  return (
    <>
      <div className="tableWrap">
        <table className="perfTable">
          <thead><tr><th>모델</th>{cols.map(([t]) => <th key={t}>{t}</th>)}</tr></thead>
          <tbody>
            {list.map((r) => (
              <tr key={idOf(r)} className={r.model === selected.split("|")[0] ? "selected" : ""}>
                <td>{nameOf(r.model)}</td>{cols.map(([t, f]) => <td key={t}>{f(r)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <dl className="glossary">
        {samsung ? (
          <>
            <div><dt>매수 정밀도</dt><dd>“오른다”고 했을 때 실제로 오른 비율</dd></div>
            <div><dt>하락 재현율</dt><dd>실제로 떨어진 경우 중 미리 맞힌 비율</dd></div>
            <div><dt>오차 감소율</dt><dd>과거 평균으로 예측할 때보다 오차가 줄어든 정도. 0보다 크면 더 정확</dd></div>
            <div><dt>매매 지표</dt><dd>연평균 수익률부터 회전율까지는 전부/전무 방식 기준</dd></div>
          </>
        ) : (
          <>
            <div><dt>순위 상관</dt><dd>예측 순위와 실제 수익률 순위가 닮은 정도. 0이면 무관</dd></div>
            <div><dt>상위−하위 차이</dt><dd>예측이 높은 20%와 낮은 20%의 실제 수익률 차이</dd></div>
          </>
        )}
      </dl>
    </>
  );
}

function LineChart({ dates, series, title, axis, format, height: H, oneYear, fromZero }) {
  const ref = useRef(null);
  const [at, setAt] = useState(null);
  const [W, setW] = useState(1000);
  useEffect(() => {
    const svg = ref.current.querySelector("svg");
    const watch = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))));
    watch.observe(svg);
    return () => watch.disconnect();
  }, []);
  const L = 72, R = 12, T = 12, B = 28;
  const n = dates.length;
  const every = series.flatMap((s) => s.values);
  const rawMax = Math.max(...every, ...(fromZero ? [0] : []));
  const rawMin = Math.min(...every, ...(fromZero ? [0] : []));
  const span = rawMax - rawMin || 0.01;
  const unit = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * unit).find((s) => span / s <= 5);
  const low = Math.floor(rawMin / step + 1e-9) * step;
  const top = Math.ceil(rawMax / step - 1e-9) * step;
  const x = (i) => L + (i / (n - 1)) * (W - L - R);
  const y = (v) => H - B - ((v - low) / (top - low)) * (H - T - B);
  const path = (a) => a.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = Array.from({ length: Math.round((top - low) / step) + 1 }, (_, i) => low + i * step);
  const cut = oneYear ? 7 : 4;
  const spacing = oneYear ? (W < 600 ? 3 : 1) : (W < 600 ? 5 : 2);
  const marks = dates.map((d, i) => [d, i]).filter(([d, i]) => i > 0 && d.slice(0, cut) !== dates[i - 1].slice(0, cut)
    && Number(oneYear ? d.slice(5, 7) : d.slice(0, 4)) % spacing === 0);
  const clamp = (i) => Math.min(n - 1, Math.max(0, i));
  const move = (e) => {
    const box = ref.current.querySelector("svg").getBoundingClientRect();
    setAt(clamp(Math.round(((((e.clientX - box.left) / box.width) * W - L) / (W - L - R)) * (n - 1))));
  };
  const key = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    setAt((i) => clamp((i ?? n - 1) + d));
  };
  return (
    <div className="equity" ref={ref} onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onKeyDown={key} onBlur={() => setAt(null)}
        aria-label={`${title}: ${series.map((s) => s.name).join(", ")}. 좌우 화살표로 날짜를 옮깁니다.`}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="gridLine" x1={L} x2={W - R} y1={y(t)} y2={y(t)} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end">{axis(t)}</text>
          </g>
        ))}
        {marks.map(([d, i]) => <text key={d} x={x(i)} y={H - 8} textAnchor="middle">{oneYear ? `${Number(d.slice(5, 7))}월` : d.slice(0, 4)}</text>)}
        {[...series].reverse().map((s) => <path key={s.cls} className={`eqLine ${s.cls}`} d={path(s.values)} />)}
        {at !== null ? (
          <g>
            <line className="cross" x1={x(at)} x2={x(at)} y1={T} y2={H - B} />
            {series.map((s) => <circle key={s.cls} className={`dot ${s.cls}`} cx={x(at)} cy={y(s.values[at])} r="5" />)}
          </g>
        ) : null}
      </svg>
      {at !== null ? (
        <div className={`tip ${at > n / 2 ? "left" : ""}`} style={{ left: `${16 + x(at)}px` }} role="status">
          <b>{dates[at]}</b>
          {series.map((s) => <span key={s.cls}><i className={`key ${s.cls}`} />{s.name} {format(s.values[at])}</span>)}
        </div>
      ) : null}
    </div>
  );
}
