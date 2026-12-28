import modelStocks from "./modelStocks.json";
import { RULES, today } from "./opinion";
import { Card, LinkButton, Row } from "./ui";
import ui from "./ui.module.css";

// experiments/gl_chin4/scores.csv and money.csv (a test compares the numbers)
const GL_TEST = { r2: "−0.38%", r0_r2: "1.02%", money: "3,015만원", r0_money: "6,499만원" };

/** The fixed rule, and what it says for the last saved forecast (decided by the daily job). */
export function RuleCard({ summary, link }) {
  const now = today(summary);
  return (
    <Card title="사고파는 규칙">
      {RULES.map((r) => <Row key={r.label} {...r} />)}
      {now ? <Row {...now} /> : null}
      <p className={ui.small}>
        하루에 한 번, 장이 끝난 뒤의 1일 예측만 보고 정해요. 거래는 다음 거래일 시가에 하고, 한 번 거래할 때 비용 0.15%를 뺀다고 가정해요.
        시험 중인 가상 매매 규칙이라 실제 주문은 없어요. 과거 시험에서 계속 보유하는 것보다 낫다고 확인되지 않았어요.
      </p>
      {link ? <LinkButton href="/record" quiet>규칙대로 한 기록 보기</LinkButton> : null}
    </Card>
  );
}

/** Where each model can be used: configs/ra_tchin_g22.yaml (Samsung only), configs/gl_chin4.yaml and docs/research/s0/gl_chin_stocks.csv. */
export function StocksCard() {
  return (
    <Card title="모델을 쓸 수 있는 종목">
      <Row label="선형 기준 모델 (CHIN 아님)" note="지금 화면의 예측을 만드는 모델이에요. 변수 사이의 상호작용은 없어요. 삼성전자 자료로만 배워서 다른 종목에는 쓸 수 없어요." value="삼성전자" />
      <Row label="GL-CHIN" note="여러 종목을 함께 배우는 새 모델이에요. 과거 시험에서 R0보다 낫지 않아 이 화면의 예측에는 쓰지 않아요." value={`삼성전자 외 ${modelStocks.length}개`} />
      <p>
        GL-CHIN은 해마다 거래대금이 큰 코스피 보통주 100개를 골라 써요. 삼성전자에는 맞춤 보정까지 하고, 나머지 종목은 공통 모델로만 계산할 수 있어요.
        계산할 수 있다는 뜻이지, 잘 맞힌다고 확인됐다는 뜻은 아니에요.
      </p>
      <Row label="1일 예측력 (R²)" note={`삼성전자 과거 시험, R0는 ${GL_TEST.r0_r2}`} value={GL_TEST.r2} />
      <Row label="1,000만원을 규칙대로 굴린 결과" note={`2007년 10월 ~ 2024년 12월, R0는 ${GL_TEST.r0_money}`} value={GL_TEST.money} />
      <details className={ui.more}>
        <summary>2024년 기준 {modelStocks.length}개 종목 보기</summary>
        <ul>{modelStocks.map((s) => <li key={s.symbol}>{s.name}<small>{s.symbol}</small></li>)}</ul>
      </details>
      <p className={ui.small}>2024년에 고른 종목 가운데 지금도 상장된 종목이에요. 코스닥 종목, 우선주, 해외 종목은 배운 적이 없어 쓸 수 없어요.</p>
    </Card>
  );
}
