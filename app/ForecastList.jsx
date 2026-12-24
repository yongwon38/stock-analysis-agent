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

export function ModelCard({ row }) {
  return (
    <>
      <Row label="모델" note={row.version} value={row.name} />
      <Row label="상태" value={row.status === "adopted" ? "채택된 모델" : "시험 중"} tone={row.status === "adopted" ? "good" : "warn"} />
      <Row label="배운 자료" value={`${row.fitted_until}까지`} />
      <p className={ui.small}>과거 시험에서 가운데 값은 과거평균과 거의 같았어요. 날마다 주로 달라지는 것은 예측 범위예요. 투자 판단의 근거로 쓰기에는 아직 일러요.</p>
    </>
  );
}

export const opinionText = (r) => OPINIONS[r.opinion];
