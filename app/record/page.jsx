"use client";

import { useState } from "react";
import { day, HORIZONS, OPINIONS, outcome, percent, scores, won } from "../opinion";
import { Card, Row, Screen } from "../ui";
import ui from "../ui.module.css";
import { useApi } from "../useApi";

const NOTE = "예측을 결과가 나오기 전에 저장하고, 나중에 맞았는지 채점해요. 틀린 기록도 지우지 않아요.";

export default function RecordPage() {
  const { loading, failed, data } = useApi("/api/record");
  const [h, setH] = useState(1);
  if (loading) return <Screen title="기록을 불러오고 있어요" />;
  if (failed) return <Screen title="기록을 불러오지 못했어요" note="잠시 뒤 새로고침해 주세요." />;
  if (!data.rows.length) {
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
      <Card title="기간별 성적">
        <div className={ui.chips} role="group" aria-label="기간 고르기">
          {Object.keys(HORIZONS).map(Number).map((k) => (
            <button key={k} type="button" aria-pressed={h === k} onClick={() => setH(k)}>{HORIZONS[k]}</button>
          ))}
        </div>
        {scores(s?.horizons?.[h], s?.min_scored).map((r) => <Row key={r.label} {...r} />)}
        {h > 1 ? <p className={ui.small}>매일 만든 예측의 기간이 서로 겹쳐서, 횟수만큼 독립된 결과는 아니에요.</p> : null}
      </Card>
      <Card title="예측대로 샀다면"><Money m={s?.money} /></Card>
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
