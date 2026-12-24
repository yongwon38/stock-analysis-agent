"use client";

import { useState } from "react";
import { day, HORIZONS, won } from "../../opinion";
import css from "./RangeChart.module.css";

const W = 360, H = 240, TOP = 14, BOTTOM = 34, LEFT = 52, RIGHT = 356;
const SHORT = { 1: "1일", 5: "5일", 20: "1개월", 60: "3개월", 120: "6개월" };

/** Closes as a line; each horizon as its own bar, not joined, because the ranges are not one path. */
export default function RangeChart({ prices, forecasts }) {
  const [at, setAt] = useState(null);
  const split = forecasts.length ? 184 : RIGHT;
  const values = [...prices.map((p) => p.close), ...forecasts.flatMap((f) => [f.price_low, f.price_high])];
  const min = Math.min(...values), max = Math.max(...values), pad = (max - min) * 0.05 || 1;
  const y = (v) => TOP + ((max + pad - v) / (max - min + 2 * pad)) * (H - TOP - BOTTOM);
  const x = (i) => LEFT + (i / Math.max(prices.length - 1, 1)) * (split - LEFT - 14);
  const slot = (RIGHT - split) / (forecasts.length || 1);
  const bar = (i) => split + slot * (i + 0.5);
  const path = prices.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.close).toFixed(1)}`).join("");
  const grid = [min, (min + max) / 2, max];

  function move(e) {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    if (forecasts.length && px >= split - 6) setAt({ f: Math.max(0, Math.min(forecasts.length - 1, Math.floor((px - split) / slot))) });
    else setAt({ p: Math.max(0, Math.min(prices.length - 1, Math.round(((px - LEFT) / (split - LEFT - 14)) * (prices.length - 1)))) });
  }

  const p = at?.p !== undefined ? prices[at.p] : null;
  const f = at?.f !== undefined ? forecasts[at.f] : null;
  const last = prices[prices.length - 1];
  return (
    <figure className={css.figure}>
      <figcaption className={css.read} aria-live="polite">
        {p ? `${day(p.date)} 종가 ${won(p.close)}`
          : f ? `${HORIZONS[f.horizon]} ${won(f.price_low)} ~ ${won(f.price_high)}, 가운데 ${won(f.price_median)}`
            : "그래프를 누르면 값을 볼 수 있어요"}
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className={css.svg} role="img" onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)}
        aria-label={`최근 ${prices.length}거래일 종가${forecasts.length ? "와 기간별 예측 범위. 값은 아래 목록에도 있어요." : ""}`}>
        {grid.map((v) => (
          <g key={v}>
            <line className={css.grid} x1={LEFT} x2={RIGHT} y1={y(v)} y2={y(v)} />
            <text className={css.label} x={LEFT - 8} y={y(v) + 4}>{Math.round(v).toLocaleString("ko-KR")}</text>
          </g>
        ))}
        <path className={css.line} d={path} />
        {forecasts.map((r, i) => (
          <g key={r.horizon} className={at?.f === i ? css.on : undefined}>
            <rect className={css.bar} x={bar(i) - 7} width="14" rx="4" y={y(r.price_high)} height={y(r.price_low) - y(r.price_high)} />
            <line className={css.median} x1={bar(i) - 9} x2={bar(i) + 9} y1={y(r.price_median)} y2={y(r.price_median)} />
            <text className={css.tick} x={bar(i)} y={H - 12}>{SHORT[r.horizon]}</text>
          </g>
        ))}
        <text className={css.start} x={LEFT} y={H - 12}>{prices[0].date.slice(5).replace("-", "/")}</text>
        <text className={css.end} x={x(prices.length - 1)} y={H - 12}>{last.date.slice(5).replace("-", "/")}</text>
        {p ? <line className={css.cross} x1={x(at.p)} x2={x(at.p)} y1={TOP} y2={H - BOTTOM} /> : null}
        <circle className={css.dot} cx={x(p ? at.p : prices.length - 1)} cy={y((p || last).close)} r="4" />
      </svg>
      {forecasts.length ? (
        <ul className={css.legend}>
          <li><i className={css.keyLine} />종가</li>
          <li><i className={css.keyBar} />예측 범위(10~90%)</li>
          <li><i className={css.keyMedian} />가운데 값</li>
        </ul>
      ) : null}
    </figure>
  );
}
