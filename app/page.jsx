"use client";

import { ForecastList, ModelCard } from "./ForecastList";
import { change, day, headline, percent, scores } from "./opinion";
import { RuleCard } from "./ModelGuide";
import { Card, LinkButton, Row, Screen } from "./ui";
import { useApi } from "./useApi";

export default function TodayPage() {
  const { loading, failed, data } = useApi("/api/forecasts");
  const record = useApi("/api/record");
  if (loading) return <Screen title="예측을 불러오고 있어요" />;
  if (failed) return <Screen title="예측을 불러오지 못했어요" note="잠시 뒤 새로고침해 주세요. 계속되면 운영 상태를 확인해 주세요." />;
  const top = headline(data.latest, new Date());
  if (!top) return <Empty run={data.run} />;
  const one = data.latest.find((r) => r.horizon === 1);
  const diff = change(data.latest, data.previous);
  const s = record.data?.summary;
  return (
    <Screen title={top.title} note={top.note}>
      <Card title="다음 거래일">
        <Row label="오를 확률" note={diff ? `직전 예측(${day(diff.from)})과 비교 ${diff.text}` : "비교할 직전 예측이 아직 없어요"} value={percent(one.prob_up, 1)} />
        <p>45%에서 55% 사이면 방향이 뚜렷하지 않다고 봐요.</p>
        <LinkButton href="/stocks/005930" quiet>그래프로 보기</LinkButton>
      </Card>
      <Card title="기간별 예측"><ForecastList rows={data.latest} /></Card>
      <RuleCard summary={s} link />
      <Card title="지금까지 1일 예측">
        {record.failed ? <p>기록을 불러오지 못했어요.</p>
          : scores(s?.horizons?.["1"], s?.min_scored).slice(0, 4).map((r) => <Row key={r.label} {...r} />)}
        <LinkButton href="/record" quiet>기록 모두 보기</LinkButton>
      </Card>
      <Card title="이 예측을 만든 모델"><ModelCard row={one} /></Card>
    </Screen>
  );
}

function Empty({ run }) {
  return (
    <Screen title="아직 저장된 예측이 없어요" note={run?.reason || "거래일 저녁에 첫 예측을 저장하면 여기서 가장 먼저 보여드려요."}>
      <Card title="지금 볼 수 있는 것">
        <p>과거 자료로 시험한 모델의 성적을 먼저 확인할 수 있어요.</p>
        <LinkButton href="/performance">모델 성능 보기</LinkButton>
        <LinkButton href="/portfolio" quiet>내 투자 적어 두기</LinkButton>
      </Card>
    </Screen>
  );
}
