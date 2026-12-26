"use client";

import { useState } from "react";
import { day, HORIZONS, OPINIONS, outcome, percent, scores, trading, won } from "../opinion";
import { Card, Row, Screen } from "../ui";
import ui from "../ui.module.css";
import { useApi } from "../useApi";

const NOTE = "예측을 결과가 나오기 전에 저장하고, 나중에 맞았는지 채점해요. 틀린 기록도 지우지 않아요.";

export default function RecordPage() {
  const { loading, failed, data } = useApi("/api/record");
  const [h, setH] = useState(1);
  if (loading) return <Screen title="기록을 불러오고 있어요" />;
  if (failed) return <Screen title="기록을 불러오지 못했어요" note="잠시 뒤 새로고침해 주세요." />;
  if (!data.rows.length && !data.trading) {
    return (
      <Screen title="아직 쌓인 기록이 없어요" note={NOTE}>
        <Card title="기록은 이렇게 쌓여요">
          <p>거래일 저녁마다 다섯 기간의 예측을 저장해요. 1일 예측은 다음 거래일 저녁에, 6개월 예측은 약 6개월 뒤에 채점해요.</p>
        </Card>
      </Screen>
    );
  }
  const s = data.summary;
  const rows = data.rows.filter((r) => r.horizon === h);
  const scored = s?.horizons?.["1"]?.n || 0;
  return (
    <Screen title={scored ? `1일 예측을 ${scored}번 채점했어요` : "첫 결과를 기다리고 있어요"} note={NOTE}>
      <Trading t={data.trading} />
      <Card title="오늘 화면 예측의 기간별 성적">
        <div className={ui.chips} role="group" aria-label="기간 고르기">
          {Object.keys(HORIZONS).map(Number).map((k) => (
            <button key={k} type="button" aria-pressed={h === k} onClick={() => setH(k)}>{HORIZONS[k]}</button>
          ))}
        </div>
        {scores(s?.horizons?.[h], s?.min_scored).map((r) => <Row key={r.label} {...r} />)}
        {h > 1 ? <p className={ui.small}>매일 만든 예측의 기간이 서로 겹쳐서, 횟수만큼 독립된 결과는 아니에요.</p> : null}
      </Card>
      <Card title="오늘 화면의 예측을 따랐다면"><Money m={s?.money} /></Card>
      <Card title={`날짜별 기록 · ${HORIZONS[h]}`}>
        {rows.map((r) => {
          const o = outcome(r);
          return (
            <Row key={r.as_of_date} label={day(r.as_of_date)} value={o.verdict ? `${o.text} · ${o.verdict}` : o.text} tone={o.tone}
              note={`${OPINIONS[r.opinion]} · 오를 확률 ${percent(r.prob_up, 1)} · ${won(r.price_low)} ~ ${won(r.price_high)}`} />
          );
        })}
      </Card>
    </Screen>
  );
}

function Trading({ t }) {
  const v = t ? trading(t) : null;
  return (
    <>
      <Card title="가상 매매">
        <p>다음 거래일 예측이 +0.30%보다 높으면 사고, −0.30%보다 낮으면 팔아요. 그 사이면 그대로 둬요. 거래는 다음 거래일 시가에 했다고 가정해요.</p>
        {v ? v.now.map((r) => <Row key={r.label} {...r} />) : <p>아직 저장된 예측이 없어요. 첫 예측을 저장한 날부터 쌓여요.</p>}
        {v?.money.map((r) => <Row key={r.label} {...r} />)}
        {v && !v.period ? <p>며칠 지나면 1,000만원으로 시작한 가상 결과를 보여드려요.</p> : null}
        <p className={ui.small}>
          {v?.period ? `${v.period} 1,000만원으로 계산했고, 한 번 거래할 때 비용 0.15%를 뺐어요. ` : ""}
          시험 중인 모델(R0{t ? `, ${t.version}` : ""})의 가상 기록이에요. 실제 주문은 없고 세금과 배당은 넣지 않았어요. 과거 시험에서는 계속 보유하는 것보다 낫다고 확인되지 않았어요.
        </p>
      </Card>
      {v ? <Card title="날짜별 가상 매매">{v.log.map((r) => <Row key={r.label} {...r} />)}</Card> : null}
    </>
  );
}

function Money({ m }) {
  if (!m) return <p>예측을 저장하고 며칠 지나면 1,000만원으로 시작한 가상 결과를 보여드려요.</p>;
  return (
    <>
      <Row label="예측을 따른 결과" note={`비용 0.15%면 ${won(m.model_cost)}`} value={won(m.model)} />
      <Row label="계속 보유한 결과" note={`비용 0.15%면 ${won(m.hold_cost)}`} value={won(m.hold)} />
      <p className={ui.small}>{day(m.from)}부터 {day(m.to)}까지 1,000만원으로 계산한 가상 결과예요. 1일 예측에 따라 다음 날 시가에 비중을 맞춘다고 가정했고, 실제 주문은 없어요.</p>
    </>
  );
}
