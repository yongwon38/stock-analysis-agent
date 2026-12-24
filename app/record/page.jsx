import { Card, Row, Screen } from "../ui";

export const metadata = { title: "예측 기록 | 주가 예측" };

export default function RecordPage() {
  return (
    <Screen title="아직 쌓인 기록이 없어요" note="예측을 결과가 나오기 전에 저장하고, 나중에 맞았는지 채점해요.">
      <Card title="여기에 나올 내용">
        <Row label="날짜별 예측과 결과" note="틀린 기록도 지우지 않아요" value="준비 중" tone="muted" />
        <Row label="오른다고 했을 때 맞힌 비율" value="준비 중" tone="muted" />
        <Row label="내린다고 했을 때 맞힌 비율" value="준비 중" tone="muted" />
        <Row label="예측력 (R²)" value="준비 중" tone="muted" />
      </Card>
    </Screen>
  );
}
