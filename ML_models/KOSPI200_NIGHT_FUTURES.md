# KOSPI 200 야간선물 데이터

## 저장 컬럼

`market_data_daily_wide`에 다음 원시 컬럼을 저장한다.

- `futures_kospi200_night_open`
- `futures_kospi200_night_high`
- `futures_kospi200_night_low`
- `futures_kospi200_night_close`
- `futures_kospi200_night_volume`

KRX 규칙에 따라 18:00부터 다음 날 06:00까지의 세션은 세션 종료일을
`trade_date`로 사용한다. Provider는 KIS 국내선물옵션 분봉 시세 API만 사용하며
주문 및 계좌 API는 호출하지 않는다.

## 환경 변수

```text
KIS_APP_KEY=...
KIS_APP_SECRET=...
```

최근월물 코드는 결제월의 두 번째 목요일을 기준으로 자동 선택한다. 긴급하게
특정 월물을 고정해야 할 때만 아래 변수를 사용한다.

```text
KIS_KOSPI200_FUTURES_SYMBOL=A01609
```

## 실행

```powershell
python -m pipelines.backfill_wide_market_data `
  --start 2026-07-01 `
  --end 2026-07-10 `
  --scope futures `
  --provider kis_night_futures
```

KIS 키가 설정되어 있으면 `run_daily_wide_market_data`의 기본 작업에도 야간선물
수집이 자동 추가된다. 키가 없으면 기존 일일 배치는 영향을 받지 않는다.

## ML 피처

AGBM 실험은 야간선물 완전 행이 120개 이상이면 학습 시작일을 최초 완전 행으로
조정하고 다음 피처를 만든다.

- `futures_kospi200_night_return`: `log(night_close / night_open)`
- `futures_kospi200_night_range`: `log(night_high / night_low)`
- `futures_kospi200_night_basis`: 야간 종가 - 직전 KOSPI 200 현물 종가

초기 KRX 자체 야간시장 데이터가 전체 2006년 이후 데이터에서 결측률 50%를
넘어 자동 제외되는 문제를 막기 위해, 야간선물 사용 시 유효한 공통 기간으로
학습 범위를 제한한다.
