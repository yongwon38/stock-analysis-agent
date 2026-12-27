"use client";

import { ForecastList, ModelCard, opinionText } from "../../ForecastList";
import { RuleCard, StocksCard } from "../../ModelGuide";
import { day, HORIZONS, percent, won } from "../../opinion";
import { Card, LinkButton, Row, Screen } from "../../ui";
import { useApi } from "../../useApi";
import RangeChart from "./RangeChart";

export default function StockView({ symbol, name, market }) {
  const { loading, failed, data } = useApi("/api/forecasts");
  const record = useApi("/api/record");
  const about = `${symbol} · ${market}`;
  if (loading) return <Screen title={name} note={`${about} · 불러오고 있어요`} />;
  if (failed) return <Screen title={name} note={`${about} · 자료를 불러오지 못했어요. 잠시 뒤 새로고침해 주세요.`} />;
  const { latest, prices } = data;
  const last = prices[prices.length - 1];
  return (
    <Screen title={last ? `${name} ${won(last.close)}` : name} note={last ? `${about} · ${day(last.date)} 종가` : about}>
      <Card title={latest.length ? "최근 주가와 예측 범위" : "최근 주가"}>
        {prices.length ? <RangeChart prices={prices.slice(-60)} forecasts={latest} /> : <p>주가 자료가 없어요.</p>}
      </Card>
      {latest.length ? (
        <>
          <Card title="기간별 예측"><ForecastList rows={latest} /></Card>
          <Card title="의견이 나온 규칙">
            <p>오를 확률이 55% 이상이면 오를 가능성, 45% 이하면 내릴 가능성이 더 크다고 해요. 그 사이는 방향이 뚜렷하지 않다고 봐요.</p>
            {latest.map((r) => <Row key={r.horizon} label={HORIZONS[r.horizon]} note={opinionText(r)} value={percent(r.prob_up, 1)} />)}
          </Card>
          <Card title="이 예측을 만든 모델">
            <Row label="예측 기준일" value={day(latest[0].as_of_date)} />
            <ModelCard row={latest[0]} />
          </Card>
        </>
      ) : (
        <Card title="아직 저장된 예측이 없어요">
          <p>매일 예측을 시작하면 주가 옆에 기간별 예측 범위를 함께 보여드려요.</p>
          <LinkButton href="/performance" quiet>과거 시험 성적 보기</LinkButton>
        </Card>
      )}
      <RuleCard summary={record.data?.summary} />
      <StocksCard />
    </Screen>
  );
}
