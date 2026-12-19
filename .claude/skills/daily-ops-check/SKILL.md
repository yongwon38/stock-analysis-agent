---
name: daily-ops-check
description: Use when checking the daily operational state of the data pipeline, forecasts, drift, realized-label performance, orders and risk limits, and deciding whether to recommend a halt or baseline fallback.
---

# daily-ops-check

일일 운영 상태 점검 절차. 점검만 하고 권고한다. 킬스위치 해제, 주문 실행, 위험 한도·단계 변경은 하지 않는다.

**기본 동작 (루트 CLAUDE.md):** 이상 징후(데이터 결측, drift, 한도 초과, 예측 실패) 시 baseline fallback
또는 매매 정지가 기본 동작이다. 운영 모니터링의 T-CHIN 원문 요구사항은
`docs/research/tchin_v2/REQUIREMENTS.md`의 아래 ID 항목(원문 인용)을 그대로 적용한다. 인용된 ID에 `출처 차이:`
상대 ID가 있으면 그 상대 ID도 합집합으로 적용한다. 매매 정지는 프로젝트 운영 규칙이다.

- **SPEC-§9-10**
> 운영: daily batch inference, 데이터 지연·missing/stale rate·drift·실현 레이블 도착 후 calibration/GPU runtime 모니터링; failure 시 검증된 baseline fallback.
- **SPEC-§9-11**
> 1/60/120일 성과를 실제 도착 시간에 맞춰 분리 모니터링.
- **PAPER-§8.2-04**
> 운영에서는 daily batch 추론과 기준 모델 fallback, model/reference version, stale/missing rate와 데이터 drift, 실현 레이블 도착 이후 horizon별 성능·calibration을 감시한다.

## 절차

- [ ] **단계·킬스위치 확인.** `config/stage.yaml`의 현재 단계를 읽는다. 킬스위치는 DB 플래그와 로컬 파일
      `config/KILL_SWITCH` 중 **하나라도** 정지면 정지다. 파일이 존재하면 정지 상태이고, DB를 읽을 수 없으면
      정지로 간주한다(`trading/CLAUDE.md` 2절). 상태를 보고에 적는다.
- [ ] **파이프라인 실행 결과.** 마지막 실행 기록(`data/local/last_pipeline_run.json`의 `finished_at`,
      `status`)과 `pipelines.run_daily_wide_market_data` 로그를 확인한다. 실패·미실행이면 이상으로 기록한다.
      `data/local/last_pipeline_run.json`이 없으면 미실행으로 기록한다(이상).
- [ ] **데이터 결측·지연.** 자산·변수별 최신 `available_at`, 결측·stale 비율, 예정 대비 지연을 확인한다
      (`services/data_gateway/market_data_lake/data_quality.py` 검사 결과, `tests/integration/test_market_data_quality.py`).
      원문 항목 SPEC-§9-10, PAPER-§8.2-04, SPEC-§1.2-04, SPEC-§1.2-05와 SPEC-§1.2-04의 논문 상대 항목을
      그대로 적용한다.
  - **PAPER-§2.2-03**
> 관측시간·발표시간·vintage, 결측 mask, stale age를 함께 저장한다.
  - **SPEC-§1.2-01**
> 각 관측치에 event_time, available_at, source_id, vintage, asset, value를 보관.
- [ ] **예측 생성 여부.** 오늘 예측이 모든 대상 종목·horizon에 대해 생성되었는지, 모델 버전·reference
      version(PAPER-§8.2-04의 "model/reference version")·예측 시점·데이터 기준일이 붙어 있는지 확인한다.
      실패 시 이상으로 기록한다.
- [ ] **drift.** 입력 데이터 drift 지표를 확인한다. 감시 대상은 SPEC-§9-10, PAPER-§8.2-04 항목을 그대로 적용한다.
- [ ] **실현 레이블 도착분 성과.** 위 원문 SPEC-§9-11, PAPER-§8.2-04 항목대로 성과·calibration을
      확인한다. 지표는 REQUIREMENTS.md의 SPEC-§8.1-09, PAPER-§7.2-05 항목을
      그대로 적용하고 코드로 계산한 값만 보고한다.
- [ ] **주문·한도 상태 (S2 이상).** 당일 주문·체결·거부 기록과 사유를 확인하고 `config/risk_limits.yaml`
      한도(`max_daily_loss_pct`, `max_position_weight_pct`, `max_order_value_krw`, `max_orders_per_day`,
      `allowed_symbols`)와 대조한다. 값이 `null`이면 주문이 거부되어야 정상이다. 실주문 3중 조건
      (단계 S3 이상, `TRADING_MODE=live`, 킬스위치 해제)이 의도대로인지 확인한다. 주문 API는 호출하지 않는다.
- [ ] **누수 hook 테스트 (전날 데이터 코드 변경이 있었으면).**
      `PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/test_leakage.py tests/integration/test_market_data_quality.py -q -p no:cacheprovider`
      `tests/test_leakage.py`(SPEC-§9-01 원문 위치)는 아직 없으며 만들 대상이다. 생기기 전에는 있는 테스트
      (`tests/integration/test_market_data_quality.py`)만 실행하고, 누수 테스트 부재는 통과가 아니라 공백(gap)으로
      보고한다.
- [ ] **이상 시 정지/fallback 권고.** 이상 항목마다 권고를 정한다.
  - 데이터 결측·지연, 예측 실패, drift: 검증된 baseline fallback(SPEC-§9-10, PAPER-§8.2-04) 또는 매매 정지
  - 한도 초과, 주문 이상, 킬스위치·DB 상태 불명: 매매 정지
  - Claude는 매매 정지(킬스위치 켜기)를 사용자에게 권고하고, 해제·한도 변경·단계 변경은 하지 않는다.

## 완료 조건

- 단계, 킬스위치 상태, 파이프라인 결과, 데이터 결측·지연, 예측 생성, drift, 실현 레이블 성과, 주문·한도
  상태가 모두 점검되어 보고에 있다(해당 없는 단계는 "해당 없음"으로 표기).
- 이상 항목마다 정지 또는 baseline fallback 권고가 붙어 있다.
- 보고의 수치는 모두 코드 계산 결과이고, 보호 파일·킬스위치 해제·주문은 건드리지 않았다.
