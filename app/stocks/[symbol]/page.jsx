import { notFound } from "next/navigation";
import { Card, LinkButton, Row, Screen } from "../../ui";

const STOCKS = { "005930": { name: "삼성전자", market: "코스피" } };

export const dynamicParams = false;
export const generateStaticParams = () => Object.keys(STOCKS).map((symbol) => ({ symbol }));

export default function StockPage({ params }) {
  const stock = STOCKS[params.symbol];
  if (!stock) notFound();
  return (
    <Screen title={stock.name} note={`${params.symbol} · ${stock.market}`}>
      <Card title="아직 저장된 예측이 없어요">
        <p>매일 예측을 시작하면 주가와 예측 범위를 함께 보여드려요.</p>
        <LinkButton href="/performance" quiet>과거 시험 성적 보기</LinkButton>
      </Card>
      <Card title="여기에 나올 내용">
        <Row label="기간별 예측 범위" note="1·5·20·60·120일 뒤" value="준비 중" tone="muted" />
        <Row label="의견이 나온 규칙" value="준비 중" tone="muted" />
      </Card>
    </Screen>
  );
}
