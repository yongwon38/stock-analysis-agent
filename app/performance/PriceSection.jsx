"use client";

import { useEffect, useState } from "react";
import LineChart from "./LineChart";
import actual from "./prices/actual.json";
import { bandOf, chartDays, pick } from "./prices.js";

const HORIZONS = [1, 5, 20, 60, 120];
const won = (v) => `${Math.round(v).toLocaleString("ko-KR")}원`;
const pct = (v, digits = 1, sign = false) => (v === null || v === undefined ? "–"
  : `${sign && v > 0 ? "+" : ""}${((v * 100).toFixed(digits) * 1 || 0).toFixed(digits)}%`);

/** Actual close and the price forecast for that day h trading days earlier. All figures come from price_view.py. */
export default function PriceSection({ model, label, period, horizon }) {
  const [loaded, setLoaded] = useState({ model: null, data: null, failed: false });
  const [shown, setShown] = useState(HORIZONS);
  useEffect(() => {
    let live = true;
    import(`./prices/${model}.json`).then(
      (m) => live && setLoaded({ model, data: m.default, failed: false }),
      () => live && setLoaded({ model, data: null, failed: true })
    );
    return () => { live = false; };
  }, [model]);
  const data = loaded.model === model ? loaded.data : null;
  const oneYear = period !== "all";
  const days = chartDays(actual.dates, period);
  const toggle = (h) => setShown((s) => (s.includes(h) ? s.filter((x) => x !== h) : HORIZONS.filter((x) => x === h || s.includes(x))));
  const rows = data?.metrics[period];
  const ranged = data ? data.horizons[horizon].half.some((v) => v !== null) : false; // a mean-only model has no range

  return (
    <section className="panel perfChart">
      <div className="panelHeader">
        <div><h2>실제 종가와 예측 가격</h2><p>{label} · 그날의 삼성전자 종가를 며칠 전에 얼마로 예측했는지</p></div>
      </div>
      <div className="chips">
        <span><i className="key actual" />실제 종가</span>
        {HORIZONS.map((h) => (
          <button key={h} type="button" aria-pressed={shown.includes(h)} onClick={() => toggle(h)}><i className={`key h${h}`} />{h}일 전 예측</button>
        ))}
      </div>
      {data ? (
        <>
          <LineChart key={`price${period}`} dates={pick(actual.dates, days)} oneYear={oneYear} title="실제 종가와 예측 가격"
            series={[{ name: "실제 종가", cls: "actual", values: pick(actual.close, days) },
              ...shown.map((h) => ({ name: `${h}일 전 예측`, cls: `h${h}`, values: pick(data.horizons[h].median, days) }))]}
            band={ranged && shown.includes(horizon) ? { cls: `h${horizon}`, name: `${horizon}일 전 예측 범위`, ...bandOf(data.horizons[horizon], days) } : null}
            axis={(v) => won(v)} format={won} height={340} />
          <p className="perfNote">
            {ranged
              ? `선은 예측 가격의 중앙값, 옅은 띠는 ${horizon}일 전 예측의 10~90% 범위입니다(위의 “예측 기간”에서 바꿉니다).`
              : "선은 예측 수익률로 환산한 가격입니다. 이 모델은 예측 범위를 계산하지 않습니다."}
            {oneYear ? "" : " 전체 기간은 5거래일마다 한 점씩 그렸고, 아래 표는 모든 날로 계산했습니다."}
            {" "}예측은 그때의 종가에서 출발하므로, 선이 실제 종가를 며칠 늦게 따라가는 모양은 맞힌 것이 아닙니다. 맞혔는지는 표로 봐 주세요.
          </p>
          <div className="tableWrap">
            <table className="perfTable priceTable">
              <thead>
                <tr><th>언제 예측했나</th><th>R²</th><th>상승 정밀도</th><th>하락 정밀도</th><th>평균 가격 오차</th><th>범위 안에 든 비율</th></tr>
              </thead>
              <tbody>
                {HORIZONS.filter((h) => rows?.[h]).map((h) => {
                  const r = rows[h];
                  return (
                    <tr key={h} className={h === horizon ? "selected" : ""}>
                      <td><i className={`key h${h}`} />{h}일 전<small>{r.n.toLocaleString("ko-KR")}번 예측</small></td>
                      <td>{pct(r.r2, 1, true)}</td>
                      <td>{r.n_up ? pct(r.up_precision) : "상승 예측 없음"}<small>{r.n_up ? `${r.n_up.toLocaleString("ko-KR")}번 · ` : ""}실제 상승 {pct(r.up_rate)}</small></td>
                      <td>{r.n_down ? pct(r.down_precision) : "하락 예측 없음"}<small>{r.n_down ? `${r.n_down.toLocaleString("ko-KR")}번 · ` : ""}실제 하락 {pct(r.down_rate)}</small></td>
                      <td>{pct(r.error)}<small>가격이 그대로라고 할 때 {pct(r.error_same)}</small></td>
                      <td>{r.inside === null ? "범위 없음" : <>{pct(r.inside)}<small>목표 80%</small></>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <dl className="glossary">
            <div><dt>R²</dt><dd>가격이 아니라 수익률로 계산합니다. 과거 평균으로 예측할 때보다 오차가 얼마나 줄었는지이며, 0%보다 커야 더 정확합니다.</dd></div>
            <div><dt>상승·하락 정밀도</dt><dd>“오른다”(또는 “내린다”)고 했을 때 맞은 비율. 아래의 실제 비율보다 높아야 의미가 있습니다. 가격이 그대로인 날은 뺐습니다.</dd></div>
            <div><dt>긴 예측</dt><dd>60일·120일 전 예측은 기간이 서로 많이 겹쳐, 한 해의 숫자는 몇 번의 결과에 크게 좌우됩니다.</dd></div>
          </dl>
        </>
      ) : <p className="perfNote" role="status">{loaded.failed && loaded.model === model ? "예측 자료를 불러오지 못했어요. 페이지를 새로고침해 주세요." : "예측 자료를 불러오는 중이에요."}</p>}
    </section>
  );
}
