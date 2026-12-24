const LATE_DAYS = 5; // a weekend plus holidays; longer than this needs a look
const RUN = { success: ["정상", "good"], failed: ["실패", "bad"], running: ["진행 중", "muted"] };

/** One sentence and row values from the /api/dashboard answer. */
export function summarize(data, now) {
  const latest = data.recentRuns?.[0];
  const [text, tone] = latest ? RUN[latest.status] || [latest.status, "warn"] : ["기록 없음", "warn"];
  const lastDate = data.totals?.last_data_date || null;
  const age = lastDate ? Math.floor((now - new Date(`${lastDate}T00:00:00+09:00`)) / 86400000) : Infinity;
  const late = age > LATE_DAYS;
  const title = tone === "bad" ? "마지막 수집에 실패했어요"
    : late ? "데이터가 늦어지고 있어요"
      : tone === "good" ? "데이터를 정상으로 받고 있어요" : "수집 상태를 확인해 주세요";
  return {
    title,
    note: late && lastDate ? `가장 최근 자료가 ${age}일 전이에요.` : "",
    run: { text, tone, when: latest?.finished_at ? `${koreaTime(latest.finished_at)} 끝남` : "" },
    lastDate,
    dateTone: late ? "warn" : "good"
  };
}

function koreaTime(text) {
  const d = new Date(text.replace(" ", "T").replace(/([+-]\d\d)$/, "$1:00"));
  return Number.isNaN(d.getTime()) ? text : d.toLocaleString("ko-KR", { timeZone: "Asia/Seoul", dateStyle: "medium", timeStyle: "short" });
}

const FORECAST = { saved: ["저장함", "good"], exists: ["이미 저장함", "good"], refused: ["저장하지 않음", "warn"], failed: ["실패", "bad"] };

/** Rows for the last forecast run; the reason comes from the job in plain words. */
export function forecastRun(run) {
  if (!run) return [{ label: "예측 저장", value: "시작 전", tone: "muted" }, { label: "지난 예측 채점", value: "시작 전", tone: "muted" }];
  const [value, tone] = FORECAST[run.status] || [run.status, "warn"];
  return [
    { label: "예측 저장", note: run.reason || (run.as_of_date ? `${run.as_of_date} 기준` : ""), value, tone },
    { label: "지난 예측 채점", note: `${koreaTime(run.finished_at)} 실행`, value: `${run.scored}건`, tone: "muted" }
  ];
}
