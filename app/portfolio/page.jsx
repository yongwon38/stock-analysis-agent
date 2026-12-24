"use client";

import { useEffect, useRef, useState } from "react";
import { Card, Row, Screen } from "../ui";
import ui from "../ui.module.css";
import { cost, load, parse, save } from "./items";

const EMPTY = { name: "", quantity: "", price: "" };
const FIELDS = [
  { id: "name", label: "종목 이름 또는 코드", hint: "예: 삼성전자" },
  { id: "quantity", label: "수량 (선택)", hint: "예: 10", mode: "decimal" },
  { id: "price", label: "평균 매수가 (선택)", hint: "예: 80,600", mode: "decimal" }
];
const n = (v) => v.toLocaleString("ko-KR");

export default function PortfolioPage() {
  const [items, setItems] = useState(null); // null: not read yet
  const [form, setForm] = useState(null);   // null: closed
  const [error, setError] = useState(null);
  const [removed, setRemoved] = useState(null);
  const [problem, setProblem] = useState("");
  const first = useRef(null);

  useEffect(() => {
    try {
      setItems(load(window.localStorage));
    } catch {
      setItems([]);
      setProblem("이 브라우저에 저장된 종목을 읽지 못했어요. 새로 추가하면 이전 내용을 덮어써요.");
    }
  }, []);
  const open = form !== null;
  useEffect(() => { if (open) first.current?.focus(); }, [open]);

  function store(next) {
    setItems(next);
    try {
      save(window.localStorage, next);
      setProblem("");
    } catch {
      setProblem("이 브라우저에 저장하지 못했어요. 화면을 닫으면 사라질 수 있어요.");
    }
  }

  function add(event) {
    event.preventDefault();
    const result = parse(form, items);
    if (result.error) return setError(result);
    store([...items, result.item]);
    setForm(null);
    setError(null);
    setRemoved(null);
  }

  function remove(index) {
    setRemoved({ item: items[index], index });
    store(items.filter((_, i) => i !== index));
  }

  function undo() {
    store([...items.slice(0, removed.index), removed.item, ...items.slice(removed.index)]);
    setRemoved(null);
  }

  const costs = (items || []).map(cost).filter((c) => c !== null);
  return (
    <Screen title="내 투자" note="가진 종목을 직접 적어 두는 곳이에요. 주문은 나가지 않아요.">
      {problem ? <p className={ui.problem} role="alert">{problem}</p> : null}
      {items === null ? null : open ? (
        <Card title="종목 추가">
          <form className={ui.form} onSubmit={add} noValidate>
            {FIELDS.map((f, i) => (
              <label key={f.id} htmlFor={f.id}>
                {f.label}
                <input id={f.id} ref={i ? undefined : first} value={form[f.id]} placeholder={f.hint} inputMode={f.mode}
                  autoComplete="off" maxLength={40} aria-invalid={error?.field === f.id}
                  aria-describedby={error?.field === f.id ? `${f.id}-error` : undefined}
                  onChange={(e) => { setForm({ ...form, [f.id]: e.target.value }); setError(null); }} />
                {error?.field === f.id ? <span id={`${f.id}-error`} className={ui.fieldError} role="alert">{error.error}</span> : null}
              </label>
            ))}
            <button className={ui.button} type="submit">추가하기</button>
            <button className={`${ui.button} ${ui.plain}`} type="button" onClick={() => { setForm(null); setError(null); }}>취소</button>
          </form>
        </Card>
      ) : (
        <Card title={items.length ? "내 종목" : "아직 추가한 종목이 없어요"}>
          {items.length ? null : <p>종목을 추가하면 여기에 모아서 볼 수 있어요.</p>}
          {items.map((item, i) => (
            <div className={ui.row} key={item.name}>
              <div>
                <span>{item.name}</span>
                <small>{[item.quantity && `${n(item.quantity)}주`, item.price && `평균 ${n(item.price)}원`].filter(Boolean).join(" · ") || "관심 종목"}</small>
              </div>
              <button className={ui.textButton} type="button" onClick={() => remove(i)} aria-label={`${item.name} 삭제`}>삭제</button>
            </div>
          ))}
          {costs.length ? <Row label="매수 금액 합계" note={costs.length < items.length ? "수량과 매수가를 모두 적은 종목만" : ""} value={`${n(Math.round(costs.reduce((a, b) => a + b, 0)))}원`} /> : null}
          {removed ? (
            <div className={ui.undo} role="status">
              <span>{removed.item.name}을(를) 삭제했어요.</span>
              <button className={ui.textButton} type="button" onClick={undo}>되돌리기</button>
            </div>
          ) : null}
          <button className={`${ui.button} ${items.length ? ui.quiet : ""}`} type="button" onClick={() => { setForm(EMPTY); setRemoved(null); }}>
            {items.length ? "종목 더 추가하기" : "종목 추가하기"}
          </button>
          <p className={ui.small}>지금 쓰는 이 브라우저에만 저장돼요. 다른 기기에서는 보이지 않고, 방문 기록과 사이트 데이터를 지우면 함께 사라져요.</p>
        </Card>
      )}
      <Card title="나중에 들어올 자리">
        <Row label="현재 평가금액과 예측" value="준비 중" tone="muted" />
        <Row label="모의투자 잔고와 수익" value="준비 중" tone="muted" />
        <Row label="주문 내역" value="준비 중" tone="muted" />
        <Row label="하루 한도 사용량" value="준비 중" tone="muted" />
      </Card>
    </Screen>
  );
}
