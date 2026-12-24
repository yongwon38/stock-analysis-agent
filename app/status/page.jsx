"use client";

import { useEffect, useState } from "react";
import { Card, LinkButton, Row, Screen } from "../ui";
import { useApi } from "../useApi";
import { forecastRun, summarize } from "./summary";

export default function StatusPage() {
  const [state, setState] = useState({ loading: true });
  const forecast = useApi("/api/forecasts");

  useEffect(() => {
    let live = true;
    fetch("/api/dashboard", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((data) => live && setState({ data }))
      .catch(() => live && setState({ failed: true }));
    return () => { live = false; };
  }, []);

  if (state.loading) return <Screen title="상태를 확인하고 있어요" />;
  const s = state.data ? summarize(state.data, new Date()) : null;
  return (
    <Screen
      title={s ? s.title : "상태를 불러오지 못했어요"}
      note={s ? s.note : "인터넷 연결을 확인하고 새로고침해 주세요. 계속되면 데이터베이스 연결을 확인해야 해요."}
    >
      <Card title="데이터">
        <Row label="마지막 수집" note={s?.run?.when} value={s?.run?.text || "확인 못 함"} tone={s?.run?.tone || "warn"} />
        <Row label="가장 최근 자료" note="거래일 기준" value={s?.lastDate || "확인 못 함"} tone={s ? s.dateTone : "warn"} />
        <LinkButton href="/status/data" quiet>수집한 데이터 자세히 보기</LinkButton>
      </Card>
      <Card title="예측">
        {(forecast.failed ? [{ label: "예측 상태", value: "확인 못 함", tone: "warn" }] : forecastRun(forecast.data?.run)).map((r) => <Row key={r.label} {...r} />)}
      </Card>
      <Card title="매매">
        <Row label="매매 기능" note="모의투자 단계부터 사용해요" value="아직 없음" tone="muted" />
      </Card>
    </Screen>
  );
}
