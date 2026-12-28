import { Row } from "./ui";
import { HORIZONS, OPINIONS, percent, won } from "./opinion";
import ui from "./ui.module.css";

export function ForecastList({ rows }) {
  return (
    <>
      {rows.map((r) => (
        <Row key={r.horizon} label={HORIZONS[r.horizon]} value={won(r.price_median)}
          note={`${won(r.price_low)} ~ ${won(r.price_high)} · 오를 확률 ${percent(r.prob_up)}`} />
      ))}
      <p className={ui.small}>큰 숫자는 가운데 값이고, 아래는 10번 중 8번 들어올 것으로 보는 범위예요. 기간마다 따로 계산해서 주가가 지나갈 길을 뜻하지는 않아요.</p>
    </>
  );
}

// What the past test (2007-10 to 2024-12) showed: docs/research/s0/rb_hr_chin_results.md, modelling_progress_report.md
const ABOUT = {
  r0_v1: {
    name: "선형 기준 모델 (CHIN 아님)",
    note: "변수 사이의 상호작용이 없는 선형 모델이에요. 과거평균에 삼성전자·코스피·필라델피아 반도체 지수의 최근 움직임을 더해요. 과거 시험에서 1일 예측은 과거평균보다 조금 나았지만(R² 1.04%), 1개월 이상 예측은 과거평균보다 부정확했어요. 가격 범위의 폭은 GARCH-t로 계산해요. 투자 판단의 근거로 쓰기에는 아직 일러요."
  },
  garch_t_v1: {
    note: "과거 시험에서 가운데 값은 과거평균과 거의 같았어요. 날마다 주로 달라지는 것은 예측 범위예요. 투자 판단의 근거로 쓰기에는 아직 일러요."
  }
};

export function ModelCard({ row }) {
  const about = ABOUT[row.version];
  return (
    <>
      <Row label="모델" note={row.version} value={about?.name || row.name} />
      <Row label="상태" value={row.status === "adopted" ? "채택된 모델" : "시험 중"} tone={row.status === "adopted" ? "good" : "warn"} />
      <Row label="배운 자료" value={`${row.fitted_until}까지`} />
      {about ? <p className={ui.small}>{about.note}</p> : null}
    </>
  );
}

export const opinionText = (r) => OPINIONS[r.opinion];
