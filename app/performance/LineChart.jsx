"use client";

import { useEffect, useRef, useState } from "react";

/** Lines over dates. A value may be null (no point that day). ``band``: { cls, low, high } shaded behind the lines. */
export default function LineChart({ dates, series, title, axis, format, height: H, oneYear, fromZero, band }) {
  const ref = useRef(null);
  const [at, setAt] = useState(null);
  const [W, setW] = useState(1000);
  useEffect(() => {
    const svg = ref.current.querySelector("svg");
    const watch = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))));
    watch.observe(svg);
    return () => watch.disconnect();
  }, []);
  const L = 72, R = 12, T = 12, B = 28;
  const n = dates.length;
  const every = [...series.flatMap((s) => s.values), ...(band ? [...band.low, ...band.high] : [])].filter((v) => v !== null);
  const rawMax = Math.max(...every, ...(fromZero ? [0] : []));
  const rawMin = Math.min(...every, ...(fromZero ? [0] : []));
  const span = rawMax - rawMin || 0.01;
  const unit = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * unit).find((s) => span / s <= 5);
  const low = Math.floor(rawMin / step + 1e-9) * step;
  const top = Math.ceil(rawMax / step - 1e-9) * step;
  const x = (i) => L + (i / (n - 1)) * (W - L - R);
  const y = (v) => H - B - ((v - low) / (top - low)) * (H - T - B);
  const spot = (v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`;
  const path = (a) => a.map((v, i) => (v === null ? "" : `${i && a[i - 1] !== null ? "L" : "M"}${spot(v, i)}`)).join("");
  const area = (b) => { // one closed shape per run of days that have a range
    const runs = [];
    b.low.forEach((v, i) => { if (v !== null) (i && b.low[i - 1] !== null ? runs[runs.length - 1] : (runs.push([]), runs[runs.length - 1])).push(i); });
    return runs.map((run) => `M${run.map((i) => spot(b.high[i], i)).join("L")}L${[...run].reverse().map((i) => spot(b.low[i], i)).join("L")}Z`).join("");
  };
  const ticks = Array.from({ length: Math.round((top - low) / step) + 1 }, (_, i) => low + i * step);
  const cut = oneYear ? 7 : 4;
  const spacing = oneYear ? (W < 600 ? 3 : 1) : (W < 600 ? 5 : 2);
  const marks = dates.map((d, i) => [d, i]).filter(([d, i]) => i > 0 && d.slice(0, cut) !== dates[i - 1].slice(0, cut)
    && Number(oneYear ? d.slice(5, 7) : d.slice(0, 4)) % spacing === 0);
  const clamp = (i) => Math.min(n - 1, Math.max(0, i));
  const move = (e) => {
    const box = ref.current.querySelector("svg").getBoundingClientRect();
    setAt(clamp(Math.round(((((e.clientX - box.left) / box.width) * W - L) / (W - L - R)) * (n - 1))));
  };
  const key = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    setAt((i) => clamp((i ?? n - 1) + d));
  };
  return (
    <div className="equity" ref={ref} onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onKeyDown={key} onBlur={() => setAt(null)}
        aria-label={`${title}: ${series.map((s) => s.name).join(", ")}. 좌우 화살표로 날짜를 옮깁니다.`}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="gridLine" x1={L} x2={W - R} y1={y(t)} y2={y(t)} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end">{axis(t)}</text>
          </g>
        ))}
        {marks.map(([d, i]) => <text key={d} x={x(i)} y={H - 8} textAnchor="middle">{oneYear ? `${Number(d.slice(5, 7))}월` : d.slice(0, 4)}</text>)}
        {band ? <path className={`eqBand ${band.cls}`} d={area(band)} /> : null}
        {[...series].reverse().map((s) => <path key={s.cls} className={`eqLine ${s.cls}`} d={path(s.values)} />)}
        {at !== null ? (
          <g>
            <line className="cross" x1={x(at)} x2={x(at)} y1={T} y2={H - B} />
            {series.filter((s) => s.values[at] !== null).map((s) => <circle key={s.cls} className={`dot ${s.cls}`} cx={x(at)} cy={y(s.values[at])} r="5" />)}
          </g>
        ) : null}
      </svg>
      {at !== null ? (
        <div className={`tip ${at > n / 2 ? "left" : ""}`} style={{ left: `${16 + x(at)}px` }} role="status">
          <b>{dates[at]}</b>
          {series.filter((s) => s.values[at] !== null).map((s) => <span key={s.cls}><i className={`key ${s.cls}`} />{s.name} {format(s.values[at])}</span>)}
          {band && band.low[at] !== null ? <span className="tipRange">{band.name} {format(band.low[at])} ~ {format(band.high[at])}</span> : null}
        </div>
      ) : null}
    </div>
  );
}
