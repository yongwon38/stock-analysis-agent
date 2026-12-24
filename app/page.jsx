import { Card, LinkButton, Row, Screen } from "./ui";

export default function TodayPage() {
  return (
    <Screen title="아직 매일 예측을 시작하지 않았어요" note="시작하면 오늘의 예측을 여기서 가장 먼저 보여드려요.">
      <Card title="지금 볼 수 있는 것">
        <p>과거 자료로 시험한 모델의 성적을 먼저 확인할 수 있어요.</p>
        <LinkButton href="/performance">모델 성능 보기</LinkButton>
        <LinkButton href="/portfolio" quiet>내 투자 적어 두기</LinkButton>
      </Card>
      <Card title="여기에 나올 내용">
        <Row label="내일 오를 확률" note="어제와 달라진 점도 함께" value="준비 중" tone="muted" />
        <Row label="5·20·60·120일 뒤 예측" value="준비 중" tone="muted" />
        <Row label="최근에 맞힌 횟수" value="준비 중" tone="muted" />
      </Card>
    </Screen>
  );
}
